//! Background install and the supervised ComfyUI server. IPC never waits for
//! a download: `query` reads the status snapshot and returns at once.
use crate::{
    context::Context,
    installer::{self, InstallMode, Step},
    plugin_directory,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

const BRIDGE: &str = include_str!("../runtime/bridge.py");
/// `runtime/kfd_event_age.c`, built by `build.rs`: keeps ROCr's event thread
/// from spinning a core (see the source).
const KFD_SHIM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kfd_event_age.so"));
const POM_NODES: &str = include_str!("../runtime/pom_nodes.py");
const POM_NODES_WEB: &str = include_str!("../runtime/web/pom.js");
const POM_COMPONENTS: &str = include_str!("../runtime/pom_components.py");
const POM_REMOTE: &str = include_str!("../runtime/pom_remote.py");
const POM_WORKFLOWS: &str = include_str!("../runtime/pom_workflows.py");
/// The POM nodes run inside ComfyUI (GPL-3.0) and carry its license.
const POM_NODES_LICENSE: &str = include_str!("../runtime/LICENSE");

struct Running {
    child: Child,
    stdin: ChildStdin,
}

#[derive(Clone)]
pub struct Status {
    pub phase: String,
    pub detail: String,
    port: Option<u16>,
    token: Option<String>,
    /// While installing: the current step, when it started and, for a
    /// download, the fraction done.
    step: Option<(Step, Instant, Option<f64>)>,
    /// While installing: `install` or `update`.
    mode: Option<&'static str>,
    /// When ready: the PyTorch build ComfyUI runs (`cu130`, `rocm7.2`,
    /// `cpu`...), which tells POM's GPU arbiter the card it uses.
    backend: Option<&'static str>,
}
impl Status {
    fn new(phase: &str, detail: &str) -> Self {
        Self {
            phase: phase.into(),
            detail: detail.into(),
            port: None,
            token: None,
            step: None,
            mode: None,
            backend: None,
        }
    }
    pub fn public(&self) -> Value {
        let mut public = json!({"status": self.phase, "detail": self.detail});
        if self.phase == "installing" {
            if let Some((step, since, measured)) = self.step {
                public["step"] = json!(step.code());
                public["progress"] = json!(progress_at(step, since.elapsed(), measured));
            }
            if let Some(mode) = self.mode {
                public["mode"] = json!(mode);
            }
        }
        public
    }
    pub fn upstream(&self) -> Value {
        if self.phase == "ready" {
            let mut upstream = json!({"status":"ready", "port":self.port, "token":self.token});
            if let Some(backend) = self.backend {
                upstream["backend"] = json!(backend);
            }
            upstream
        } else if self.phase == "error" {
            json!({"status":"error", "error":self.detail})
        } else {
            json!({"status":"starting"})
        }
    }
}

/// Each step's share of the bar, `(start, end)`, and for an unmeasured step
/// the time constant of its creep. PyTorch with its GPU libraries is several
/// gigabytes, so the packages own most of the bar.
fn weights(step: Step) -> (f64, f64, f64) {
    match step {
        Step::Source => (0.0, 5.0, 0.0),
        Step::Uv => (5.0, 8.0, 0.0),
        Step::Python => (8.0, 15.0, 20.0),
        Step::Packages => (15.0, 100.0, 300.0),
    }
}

/// The bar while `step` runs: a download follows its bytes, any other step
/// creeps toward its end with time and never reaches it before it finishes.
pub fn progress_at(step: Step, elapsed: Duration, measured: Option<f64>) -> u8 {
    let (start, end, tau) = weights(step);
    let fraction = match measured {
        Some(done) => done.clamp(0.0, 1.0),
        None if tau > 0.0 => 1.0 - (-elapsed.as_secs_f64() / tau).exp(),
        None => 0.0,
    };
    (start + (end - start) * 0.95 * fraction).floor() as u8
}

/// One ComfyUI server: the main one (the screen, the Chat's workflows and the
/// components given no device), or one pinned to a device a component was
/// given (`components::Device`).
pub struct Server {
    status: Mutex<Status>,
    process: Mutex<Option<Running>>,
    busy: Mutex<bool>,
    device: Option<crate::components::Device>,
}
impl Server {
    fn new(device: Option<crate::components::Device>) -> Arc<Self> {
        let status = match device {
            None => Status::new("waiting", "Install ComfyUI to begin"),
            Some(_) => Status::new("stopped", "Not started"),
        };
        Arc::new(Self {
            status: Mutex::new(status),
            process: Mutex::new(None),
            busy: Mutex::new(false),
            device,
        })
    }
    pub fn status(&self) -> Status {
        self.status.lock().unwrap().clone()
    }
    fn set(&self, phase: &str, detail: &str) {
        *self.status.lock().unwrap() = Status::new(phase, detail);
    }
    /// The file names this server writes: `comfyui.log` for the main one,
    /// `comfyui-gpu1.log` for the one on GPU 1.
    fn suffix(&self) -> String {
        self.device
            .as_ref()
            .map(|device| format!("-{}", device.tag()))
            .unwrap_or_default()
    }
    /// `None` while another launch runs; `Some(false)` when the server is
    /// already up and nothing has to start; `Some(true)` when the caller
    /// starts it, the phase already off any previous error.
    fn begin_launch(&self, restart: bool) -> Option<bool> {
        let mut busy = self.busy.lock().unwrap();
        if *busy {
            return None;
        }
        if !restart && self.status().phase == "ready" {
            return Some(false);
        }
        *busy = true;
        self.set("starting", "Starting ComfyUI");
        Some(true)
    }
    /// Stops this server's ComfyUI.
    fn stop(&self) {
        if let Some(mut running) = self.process.lock().unwrap().take() {
            // Closing stdin makes the bridge stop ComfyUI's whole process
            // group; give its grace time (5 s) to finish.
            drop(running.stdin);
            for _ in 0..70 {
                if matches!(running.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                thread::sleep(Duration::from_millis(100));
            }
            let _ = running.child.kill();
            let _ = running.child.wait();
        }
    }
}

pub struct Supervisor {
    /// The main ComfyUI.
    main: Arc<Server>,
    /// One ComfyUI per device a served component was given (`Device::key`).
    workers: Mutex<std::collections::BTreeMap<String, Arc<Server>>>,
    installer: Mutex<Option<Child>>,
    context: Mutex<Context>,
    /// The image model components this node serves (`components.rs`), kept
    /// beside ComfyUI's home, which the context sets.
    served: Mutex<Option<Arc<crate::components::Served>>>,
}
impl Supervisor {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            main: Server::new(None),
            workers: Mutex::new(Default::default()),
            installer: Mutex::new(None),
            context: Mutex::new(Context::default()),
            served: Mutex::new(None),
        })
    }
    /// ComfyUI's base directory: the workspace's state folder, else the
    /// plugin directory's `data`.
    fn home_of(context: &Context, base: &Path) -> PathBuf {
        context
            .workspace_state_dir()
            .unwrap_or_else(|| base.join("data"))
    }
    /// The served components, for this context's home.
    pub fn served(&self) -> Result<Arc<crate::components::Served>, String> {
        let mut served = self.served.lock().unwrap();
        if let Some(served) = served.as_ref() {
            return Ok(Arc::clone(served));
        }
        let base = plugin_directory()?;
        let home = Self::home_of(&self.context.lock().unwrap(), &base);
        let created = Arc::new(crate::components::Served::new(&base, &home));
        created.publish();
        *served = Some(Arc::clone(&created));
        Ok(created)
    }
    /// Whether ComfyUI was installed on this node (the screen's opt-in; the runtime itself may be shared).
    pub fn installed(&self) -> bool {
        plugin_directory()
            .map(|base| base.join(".installed").exists())
            .unwrap_or(false)
    }
    /// The main ComfyUI's status.
    pub fn status(&self) -> Status {
        self.main.status()
    }
    /// The ComfyUI of `device`, created (stopped) the first time.
    fn worker(&self, device: &crate::components::Device) -> Arc<Server> {
        let mut workers = self.workers.lock().unwrap();
        Arc::clone(
            workers
                .entry(device.key.clone())
                .or_insert_with(|| Server::new(Some(device.clone()))),
        )
    }
    /// Starts the ComfyUI of `device` when it is not up.
    pub fn launch_device(self: &Arc<Self>, device: &crate::components::Device) -> bool {
        let server = self.worker(device);
        self.launch_on(server, false)
    }
    /// Where a component's calls go: its device's ComfyUI (started when it is
    /// stopped, as after the plugin restarted), else the main one.
    pub fn upstream_of(self: &Arc<Self>, device: Option<&crate::components::Device>) -> Value {
        let Some(device) = device else {
            return self.main.status().upstream();
        };
        let server = self.worker(device);
        if server.status().phase == "stopped" {
            self.launch_on(Arc::clone(&server), false);
        }
        server.status().upstream()
    }
    /// Every running ComfyUI's address, for POM's GPU arbiter to free them all.
    pub fn upstreams(&self) -> Vec<Value> {
        let mut servers = vec![Arc::clone(&self.main)];
        servers.extend(self.workers.lock().unwrap().values().cloned());
        servers
            .iter()
            .map(|server| {
                (
                    server.device.as_ref().map(|d| d.key.clone()),
                    server.status(),
                )
            })
            .filter(|(_, status)| status.phase == "ready")
            .map(|(device, status)| {
                let mut upstream = status.upstream();
                upstream["device"] = json!(device);
                upstream
            })
            .collect()
    }
    /// Each device's ComfyUI phase (`Device::key` -> phase).
    pub fn device_phases(&self) -> std::collections::BTreeMap<String, String> {
        self.workers
            .lock()
            .unwrap()
            .iter()
            .map(|(key, server)| (key.clone(), server.status().phase))
            .collect()
    }
    /// Stops the ComfyUI of every device no served component uses any more,
    /// in the background (a stop waits for ComfyUI to exit).
    pub fn retire_unused(&self) {
        let used: Vec<String> = self
            .served()
            .map(|served| served.devices().into_iter().map(|d| d.key).collect())
            .unwrap_or_default();
        let retired: Vec<Arc<Server>> = {
            let mut workers = self.workers.lock().unwrap();
            let keys: Vec<String> = workers
                .keys()
                .filter(|key| !used.contains(key))
                .cloned()
                .collect();
            keys.iter().filter_map(|key| workers.remove(key)).collect()
        };
        if !retired.is_empty() {
            thread::spawn(move || retired.iter().for_each(|server| server.stop()));
        }
    }
    /// What the screen may see of the node's configuration (no secret).
    pub fn context_public(&self) -> Value {
        self.context.lock().unwrap().public_json()
    }
    /// The launch flags of the running server depend on the preferences; a
    /// change of them (or of the gateway key) restarts a running server.
    pub fn configure(self: &Arc<Self>, context: Context) {
        let changed = {
            let mut current = self.context.lock().unwrap();
            let changed = current.launch_identity() != context.launch_identity();
            *current = context;
            changed
        };
        // ComfyUI's home may have moved with the context.
        *self.served.lock().unwrap() = None;
        let _ = self.served();
        // The plugin is on demand: the host runs only while the screen is
        // open, so an installed ComfyUI starts right away. A fresh install
        // waits for the screen's `rpc.install`: opening it is the opt-in.
        if let Ok(base) = plugin_directory() {
            if base.join(".installed").exists() {
                self.launch(changed);
                // Each device a served component runs on has its ComfyUI too.
                let devices = self.served().map(|s| s.devices()).unwrap_or_default();
                for device in devices {
                    let server = self.worker(&device);
                    self.launch_on(server, changed);
                }
            }
        }
    }
    /// Starts the main ComfyUI.
    pub fn launch(self: &Arc<Self>, restart: bool) -> bool {
        self.launch_on(Arc::clone(&self.main), restart)
    }
    fn launch_on(self: &Arc<Self>, server: Arc<Server>, restart: bool) -> bool {
        match server.begin_launch(restart) {
            None => return false,
            Some(false) => return true,
            Some(true) => {}
        }
        let this = Arc::clone(self);
        thread::spawn(move || {
            if let Err(error) = this.start(&server) {
                server.stop();
                // Never subprocess output, environment or credentials.
                server.set("error", &error);
            }
            *server.busy.lock().unwrap() = false;
        });
        true
    }
    fn start(&self, server: &Server) -> Result<(), String> {
        let base = plugin_directory()?;
        fs::create_dir_all(&base).map_err(|_| "Cannot create ComfyUI runtime directory")?;
        private_directory(&base)?;
        server.stop();
        let context = self.context.lock().unwrap().clone();
        // Models, custom nodes, inputs, outputs and workflows belong to the
        // operator: they live in the workspace, not next to the runtime.
        let home = Self::home_of(&context, &base);
        fs::create_dir_all(home.join("custom_nodes"))
            .map_err(|_| "Cannot create ComfyUI data directory")?;
        let pin = server
            .device
            .as_ref()
            .and_then(|device| device.pin.as_ref());
        let backend = if context.feature("cpu_only") {
            "cpu"
        } else if let Some((variable, _)) = pin {
            installer::gpu_backend(variable)
        } else {
            installer::main_backend(context.feature("prefer_amd"))
        };
        // The installation (source, Python, packages) lives in `runtime/`,
        // which a machine with several nodes may share between them (one
        // bind mount); this node's opt-in and state stay in `base`. One
        // installation per PyTorch build: nodes of one machine may have
        // NVIDIA and AMD cards.
        let runtime = base.join(RUNTIME).join(backend);
        fs::create_dir_all(&runtime).map_err(|_| "Cannot create ComfyUI runtime directory")?;
        let mode = match installer::install_mode(&runtime, backend) {
            InstallMode::Fresh => Some("install"),
            InstallMode::Update => Some("update"),
            InstallMode::Installed => None,
        };
        if mode.is_some() {
            server.set("installing", "Installing ComfyUI (see install.log)");
        }
        let report = |step: Step, measured: Option<f64>| {
            let Some(mode) = mode else { return };
            let mut status = server.status.lock().unwrap();
            let since = match status.step {
                Some((current, since, _)) if current == step => since,
                _ => Instant::now(),
            };
            status.step = Some((step, since, measured));
            status.mode = Some(mode);
        };
        let lock = if mode.is_some() {
            Some(self.lock_runtime(server, &runtime)?)
        } else {
            None
        };
        let (python, source) = installer::ensure(
            &runtime,
            backend,
            |command| self.run_install_step(command, &base),
            &report,
        )?;
        drop(lock);
        fs::write(base.join(".installed"), installer::VERSION)
            .map_err(|_| "Cannot mark ComfyUI installation")?;
        remove_legacy_install(&base);
        install_pom_nodes(&home)?;
        server.set("starting", "Starting ComfyUI");

        let suffix = server.suffix();
        let bridge = base.join("bridge.py");
        fs::write(&bridge, BRIDGE).map_err(|_| "Cannot prepare ComfyUI bridge")?;
        let log = fs::File::create(base.join(format!("bridge{suffix}.log")))
            .map_err(|_| "Cannot open bridge log")?;
        let mut cmd = Command::new(&python);
        cmd.arg("-I")
            .arg(&bridge)
            .arg(&base)
            .arg(&source)
            .arg(&home)
            .current_dir(&base)
            .env_remove("PYTHONPATH")
            .env(
                "POM_COMFYUI_ARGS",
                backend_args(device_args(&context, server.device.as_ref()), backend).join("\n"),
            )
            .env("POM_COMFYUI_LOG", format!("comfyui{suffix}.log"))
            // This node's own served list and in-flight counts: the nodes of one
            // machine share ComfyUI's home, so these never live there.
            .env("POM_SERVED_FILE", crate::components::comfy_file(&base))
            .env(
                "POM_INFLIGHT_FILE",
                match &server.device {
                    Some(device) => crate::components::in_flight_file_for(&base, &device.tag()),
                    None => crate::components::in_flight_file(&base),
                },
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(log);
        for (key, value) in bridge_env(&context) {
            match value {
                Some(value) => cmd.env(key, value),
                None => cmd.env_remove(key),
            };
        }
        if let Some(preload) = kfd_preload(&base, backend)? {
            cmd.env("LD_PRELOAD", preload);
        }
        // A device's ComfyUI sees only its GPU.
        if let Some((key, value)) = server.device.as_ref().and_then(|d| d.pin.clone()) {
            // CUDA numbers its cards fastest first unless told otherwise;
            // the node's ordinals follow the PCI bus, as nvidia-smi does.
            if key == "CUDA_VISIBLE_DEVICES" {
                cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            }
            cmd.env(key, value);
        }
        #[cfg(target_os = "linux")]
        unsafe {
            use std::os::unix::process::CommandExt;
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = cmd.spawn().map_err(|_| "Cannot start the ComfyUI bridge")?;
        let stdin = child.stdin.take().ok_or("Bridge stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("Bridge stdout unavailable")?;
        *server.process.lock().unwrap() = Some(Running { child, stdin });
        let mut line = String::new();
        BufReader::new(stdout)
            .read_line(&mut line)
            .map_err(|_| "Bridge failed to start; see bridge.log")?;
        let reply: Value =
            serde_json::from_str(&line).map_err(|_| "ComfyUI failed to start; see comfyui.log")?;
        let port = reply["port"]
            .as_u64()
            .and_then(|p| u16::try_from(p).ok())
            .filter(|p| *p > 0)
            .ok_or("Invalid bridge port")?;
        let token = reply["token"]
            .as_str()
            .filter(|s| s.len() >= 16)
            .ok_or("Missing bridge token")?;
        *server.status.lock().unwrap() = Status {
            phase: "ready".into(),
            detail: "ComfyUI is running".into(),
            port: Some(port),
            token: Some(token.into()),
            step: None,
            mode: None,
            backend: Some(backend),
        };
        loop {
            thread::sleep(Duration::from_secs(2));
            let mut process = server.process.lock().unwrap();
            let Some(running) = process.as_mut() else {
                break;
            };
            if let Ok(Some(_)) = running.child.try_wait() {
                *process = None;
                drop(process);
                server.set(
                    "error",
                    &format!("ComfyUI stopped; see comfyui{suffix}.log"),
                );
                break;
            }
        }
        Ok(())
    }
    /// Another node sharing `runtime` may be installing it: wait for it, and
    /// `ensure` then finds the installation done.
    fn lock_runtime(&self, server: &Server, runtime: &Path) -> Result<fs::File, String> {
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(runtime.join(".install.lock"))
            .map_err(|_| "Cannot lock the ComfyUI runtime")?;
        let mut told = false;
        loop {
            match lock.try_lock() {
                Ok(()) => return Ok(lock),
                Err(fs::TryLockError::WouldBlock) => {
                    if !told {
                        server.set(
                            "installing",
                            "Another POM node on this machine is installing ComfyUI; waiting for it",
                        );
                        told = true;
                    }
                    thread::sleep(Duration::from_secs(1));
                }
                Err(fs::TryLockError::Error(_)) => {
                    return Err("Cannot lock the ComfyUI runtime".into())
                }
            }
        }
    }
    fn run_install_step(&self, mut command: Command, base: &Path) -> Result<(), String> {
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(base.join("install.log"))
            .map_err(|_| "Cannot open ComfyUI install log")?;
        let errors = log
            .try_clone()
            .map_err(|_| "Cannot open ComfyUI install log")?;
        command.stdin(Stdio::null()).stdout(log).stderr(errors);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
            #[cfg(target_os = "linux")]
            unsafe {
                command.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        *self.installer.lock().unwrap() = Some(
            command
                .spawn()
                .map_err(|_| "Cannot start the ComfyUI installer; see install.log")?,
        );
        loop {
            let outcome = {
                let mut installer = self.installer.lock().unwrap();
                match installer.as_mut() {
                    None => return Err("ComfyUI installation interrupted".into()),
                    Some(child) => match child.try_wait() {
                        Ok(Some(exit)) => {
                            *installer = None;
                            Some(exit)
                        }
                        Ok(None) => None,
                        Err(_) => return Err("Cannot monitor ComfyUI installation".into()),
                    },
                }
            };
            if let Some(exit) = outcome {
                return if exit.success() {
                    Ok(())
                } else if disk_full(&base.join("install.log")) {
                    Err("ComfyUI installation failed: the disk is full; free some space and install again".into())
                } else {
                    Err("ComfyUI installation failed; see install.log".into())
                };
            }
            thread::sleep(Duration::from_millis(500));
        }
    }
    pub(crate) fn stop(&self) {
        if let Some(mut child) = self.installer.lock().unwrap().take() {
            #[cfg(unix)]
            unsafe {
                libc::killpg(child.id() as i32, libc::SIGTERM);
            }
            #[cfg(windows)]
            {
                let _ = Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &child.id().to_string()])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        self.main.stop();
        let workers: Vec<Arc<Server>> = self.workers.lock().unwrap().values().cloned().collect();
        for server in workers {
            server.stop();
        }
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The node's secrets and addresses for ComfyUI's POM nodes: set (`Some`) or
/// removed so a stale value is never inherited (`None`). They travel only in
/// the child's private environment, never argv, IPC or a file.
pub fn bridge_env(context: &Context) -> Vec<(&'static str, Option<String>)> {
    let gateway = context.gateway.as_ref();
    let host_api = context.host_api.as_ref();
    let model_dirs = context
        .model_dirs
        .iter()
        .map(|dir| dir.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("\n");
    vec![
        (
            "POM_OPENAI_BASE_URL",
            gateway.map(|g| g.openai_base_url.clone()),
        ),
        ("POM_API_KEY", gateway.map(|g| g.api_key.clone())),
        (
            "POM_MODEL_DIRS",
            (!model_dirs.is_empty()).then_some(model_dirs),
        ),
        ("POM_HOST_API_URL", host_api.map(|h| h.base_url.clone())),
        ("POM_HOST_API_TOKEN", host_api.map(|h| h.token.clone())),
    ]
}

/// On a ROCm build, writes the KFD shim next to the bridge and gives the
/// `LD_PRELOAD` that loads it (ahead of any inherited one) into the bridge and
/// so into ComfyUI.
fn kfd_preload(base: &Path, backend: &str) -> Result<Option<String>, String> {
    if !backend.starts_with("rocm") || KFD_SHIM.is_empty() {
        return Ok(None);
    }
    let shim = base.join("kfd_event_age.so");
    if fs::read(&shim).ok().as_deref() != Some(KFD_SHIM) {
        fs::write(&shim, KFD_SHIM).map_err(|_| "Cannot prepare the KFD shim")?;
    }
    let shim = shim.to_string_lossy().into_owned();
    Ok(Some(match std::env::var("LD_PRELOAD") {
        Ok(inherited) if !inherited.trim().is_empty() => format!("{shim}:{inherited}"),
        _ => shim,
    }))
}

/// The command line of a server: the preferences' flags and, for a CPU
/// device, `--cpu` (a GPU device is pinned by its environment instead).
pub fn device_args(context: &Context, device: Option<&crate::components::Device>) -> Vec<String> {
    let mut args = comfy_args(context);
    if device.is_some_and(|d| d.is_cpu()) {
        args.retain(|arg| arg != "--lowvram");
        if !args.iter().any(|arg| arg == "--cpu") {
            args.push("--cpu".into());
        }
    }
    args
}

/// A CPU build of PyTorch cannot run ComfyUI's CUDA path: whatever picked it,
/// ComfyUI must be told (`--cpu`).
fn backend_args(mut args: Vec<String>, backend: &str) -> Vec<String> {
    if backend == "cpu" && !args.iter().any(|arg| arg == "--cpu") {
        args.retain(|arg| arg != "--lowvram");
        args.push("--cpu".into());
    }
    args
}

/// ComfyUI's command line after the fixed `--listen`/`--port`, one per line.
pub fn comfy_args(context: &Context) -> Vec<String> {
    let mut args = Vec::new();
    if context.feature("cpu_only") {
        args.push("--cpu".to_owned());
    } else if context.feature("low_vram") {
        // POM's own models usually hold the GPU too: keep ComfyUI's weights
        // in RAM and move them in per step.
        args.push("--lowvram".to_owned());
    }
    args
}

/// The POM nodes are this plugin's own directory inside `custom_nodes`;
/// rewriting it on every start keeps it the plugin's version.
pub(crate) fn install_pom_nodes(home: &Path) -> Result<(), String> {
    let directory = home.join("custom_nodes/pom_nodes");
    let failed = |_| "Cannot install the POM nodes".to_owned();
    fs::create_dir_all(directory.join("web")).map_err(failed)?;
    fs::write(directory.join("__init__.py"), POM_NODES).map_err(failed)?;
    fs::write(directory.join("web/pom.js"), POM_NODES_WEB).map_err(failed)?;
    fs::write(directory.join("components.py"), POM_COMPONENTS).map_err(failed)?;
    fs::write(directory.join("remote.py"), POM_REMOTE).map_err(failed)?;
    fs::write(directory.join("workflows.py"), POM_WORKFLOWS).map_err(failed)?;
    fs::write(directory.join("LICENSE"), POM_NODES_LICENSE).map_err(failed)
}

/// The installation's folder inside the plugin's directory.
const RUNTIME: &str = "runtime";

/// Releases before the shared runtime installed straight into the plugin's
/// directory; once `runtime/` works, those copies are only taking space.
fn remove_legacy_install(base: &Path) {
    for name in ["venv", "source", "source.partial", "bootstrap"] {
        let _ = fs::remove_dir_all(base.join(name));
    }
    let _ = fs::remove_file(base.join("source.tar.gz"));
    // The first shared release kept one installation straight in `runtime/`.
    let runtime = base.join(RUNTIME);
    for name in ["venv", "source", "source.partial", "bootstrap"] {
        let _ = fs::remove_dir_all(runtime.join(name));
    }
    for name in [".installed", "source.tar.gz"] {
        let _ = fs::remove_file(runtime.join(name));
    }
}

/// Whether the install log ends on the disk running out of space (only the
/// tail is read: the log grows across attempts).
fn disk_full(log: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = fs::File::open(log) else {
        return false;
    };
    let length = file.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = file.seek(SeekFrom::Start(length.saturating_sub(4096)));
    let mut tail = Vec::new();
    let _ = file.read_to_end(&mut tail);
    String::from_utf8_lossy(&tail).contains("No space left on device")
}

fn private_directory(path: &Path) -> Result<(), String> {
    #[cfg(not(unix))]
    let _ = path;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .map_err(|_| "Cannot secure ComfyUI directory")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kfd_shim_loads_only_on_rocm() {
        let base = std::env::temp_dir().join(format!("pom-comfyui-kfd-{}", std::process::id()));
        fs::create_dir_all(&base).unwrap();
        assert_eq!(kfd_preload(&base, "cu130").unwrap(), None);
        assert_eq!(kfd_preload(&base, "cpu").unwrap(), None);
        // Only a Linux build carries the shim (ROCm runs only there).
        if KFD_SHIM.is_empty() {
            assert_eq!(kfd_preload(&base, "rocm7.2").unwrap(), None);
            fs::remove_dir_all(&base).unwrap();
            return;
        }
        let preload = kfd_preload(&base, "rocm7.2").unwrap().unwrap();
        let shim = base.join("kfd_event_age.so");
        assert!(preload.starts_with(&*shim.to_string_lossy()));
        assert_eq!(fs::read(&shim).unwrap(), KFD_SHIM);
        assert_eq!(&KFD_SHIM[..4], b"\x7fELF");
        fs::remove_dir_all(&base).unwrap();
    }

    /// An absolute path on this platform (Windows needs a drive).
    fn abs(path: &str) -> String {
        if cfg!(windows) {
            format!("C:{path}")
        } else {
            path.to_owned()
        }
    }
    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn a_full_disk_is_told_apart_in_the_install_log() {
        let dir = std::env::temp_dir().join(format!("pom-comfyui-disk-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let log = dir.join("install.log");
        assert!(!disk_full(&log), "no log");
        fs::write(&log, "x".repeat(10_000) + "\nerror: Failed to install\n").unwrap();
        assert!(!disk_full(&log));
        fs::write(
            &log,
            "x".repeat(10_000) + "\n  cause: No space left on device (os error 28)\n",
        )
        .unwrap();
        assert!(disk_full(&log));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_unmeasured_step_never_reaches_its_end() {
        assert_eq!(progress_at(Step::Packages, Duration::ZERO, None), 15);
        assert!(progress_at(Step::Packages, SECOND * 100_000, None) < 100);
        let mut last = 0;
        for seconds in 0..1200 {
            let now = progress_at(Step::Packages, SECOND * seconds, None);
            assert!(now >= last, "went back at {seconds}s");
            last = now;
        }
        assert!(last > 80, "still crawling at 20 minutes: {last}");
    }

    #[test]
    fn a_measured_step_follows_its_fraction() {
        assert_eq!(progress_at(Step::Source, Duration::ZERO, Some(0.5)), 2);
        assert_eq!(progress_at(Step::Uv, Duration::ZERO, Some(1.0)), 7);
    }

    #[test]
    fn an_accepted_launch_leaves_the_error_at_once() {
        let supervisor = Supervisor::new();
        supervisor.main.set("error", "Runtime download interrupted");
        assert_eq!(supervisor.main.begin_launch(false), Some(true));
        assert_eq!(supervisor.status().phase, "starting");
        assert_eq!(
            supervisor.main.begin_launch(false),
            None,
            "a second launch while busy"
        );
    }

    #[test]
    fn status_never_leaks_token() {
        let status = Status {
            phase: "ready".into(),
            detail: "ok".into(),
            port: Some(42),
            token: Some("secret-secret-secret".into()),
            step: None,
            mode: None,
            backend: Some("rocm7.2"),
        };
        assert!(!status.public().to_string().contains("secret"));
        assert_eq!(status.upstream()["token"], "secret-secret-secret");
        assert_eq!(status.upstream()["backend"], "rocm7.2");
    }

    #[test]
    fn the_bridge_gets_the_model_dirs_and_host_api() {
        let context = Context::from_configure(&json!({
            "model_dirs": [abs("/models/full"), abs("/mnt/disk2/models")],
            "host_api": {"base_url": "http://127.0.0.1:8080/api/plugin-host", "token": "host-secret-token"}
        }))
        .unwrap();
        let env: std::collections::HashMap<_, _> = bridge_env(&context).into_iter().collect();
        assert_eq!(
            env["POM_MODEL_DIRS"].as_deref(),
            Some(format!("{}\n{}", abs("/models/full"), abs("/mnt/disk2/models")).as_str())
        );
        assert_eq!(
            env["POM_HOST_API_URL"].as_deref(),
            Some("http://127.0.0.1:8080/api/plugin-host")
        );
        assert_eq!(
            env["POM_HOST_API_TOKEN"].as_deref(),
            Some("host-secret-token")
        );
        assert!(!context
            .public_json()
            .to_string()
            .contains("host-secret-token"));
        let bare: std::collections::HashMap<_, _> =
            bridge_env(&Context::default()).into_iter().collect();
        assert_eq!(bare["POM_HOST_API_TOKEN"], None, "removed, not inherited");
    }

    #[test]
    fn preferences_choose_the_launch_flags() {
        let with = |features: Value| {
            Context::from_configure(&json!({"preferences": {"features": features}})).unwrap()
        };
        assert!(comfy_args(&with(json!({}))).is_empty());
        assert_eq!(comfy_args(&with(json!({"low_vram": true}))), ["--lowvram"]);
        assert_eq!(
            comfy_args(&with(json!({"low_vram": true, "cpu_only": true}))),
            ["--cpu"]
        );
    }

    #[test]
    fn a_cpu_build_always_runs_with_cpu() {
        let args = |list: &[&str]| list.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        assert_eq!(backend_args(args(&["--lowvram"]), "cpu"), ["--cpu"]);
        assert_eq!(backend_args(args(&["--cpu"]), "cpu"), ["--cpu"]);
        assert_eq!(backend_args(args(&["--lowvram"]), "cu130"), ["--lowvram"]);
    }

    #[test]
    fn the_pom_nodes_are_rewritten_in_their_own_directory() {
        let home = std::env::temp_dir().join(format!("pom-comfyui-nodes-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(home.join("custom_nodes/pom_nodes")).unwrap();
        fs::write(home.join("custom_nodes/pom_nodes/__init__.py"), "old").unwrap();
        install_pom_nodes(&home).unwrap();
        let text = fs::read_to_string(home.join("custom_nodes/pom_nodes/__init__.py")).unwrap();
        assert_eq!(text, POM_NODES);
        let web = fs::read_to_string(home.join("custom_nodes/pom_nodes/web/pom.js")).unwrap();
        assert_eq!(web, POM_NODES_WEB);
        let components =
            fs::read_to_string(home.join("custom_nodes/pom_nodes/components.py")).unwrap();
        assert_eq!(components, POM_COMPONENTS);
        let remote = fs::read_to_string(home.join("custom_nodes/pom_nodes/remote.py")).unwrap();
        assert_eq!(remote, POM_REMOTE);
        assert!(!text.contains("sk-"), "no key in the node source");
        fs::remove_dir_all(home).unwrap();
    }
}
