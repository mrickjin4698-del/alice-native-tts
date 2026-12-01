use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[cfg(windows)]
mod platform {
    use super::*;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::os::windows::process::CommandExt;
    use std::ptr::null;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    pub(super) fn configure(command: &mut Command) {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    pub(super) struct Tree(OwnedHandle);

    impl Tree {
        pub(super) fn attach(child: &Child) -> io::Result<Self> {
            // The Python runner waits on stdin until this job owns the process.
            unsafe {
                let handle = CreateJobObjectW(null(), null());
                if handle.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let tree = Self(OwnedHandle::from_raw_handle(handle));
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if SetInformationJobObject(
                    tree.0.as_raw_handle(),
                    JobObjectExtendedLimitInformation,
                    (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                    std::mem::size_of_val(&info) as u32,
                ) == 0
                    || AssignProcessToJobObject(tree.0.as_raw_handle(), child.as_raw_handle()) == 0
                {
                    return Err(io::Error::last_os_error());
                }
                Ok(tree)
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::*;
    use std::os::unix::process::CommandExt;

    pub(super) fn configure(command: &mut Command) {
        command.process_group(0);
    }

    pub(super) struct Tree(i32);

    impl Tree {
        pub(super) fn attach(child: &Child) -> io::Result<Self> {
            let pid = i32::try_from(child.id()).map_err(io::Error::other)?;
            Ok(Self(pid))
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            // The spawned process has its own group with this ID.
            unsafe { libc::kill(-self.0, libc::SIGKILL) };
        }
    }
}

pub(super) enum Outcome {
    Completed,
    Cancelled,
}

pub(super) fn run(
    python: &Path,
    runner: &Path,
    upstream: &Path,
    job: &Path,
    cancel: &AtomicBool,
) -> io::Result<Outcome> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(Outcome::Cancelled);
    }
    let log = File::create(job.join("job.log"))?;
    let mut command = Command::new(python);
    command
        .args(["-B", "-s", "-u", "-X", "utf8"])
        .arg(runner)
        .arg(job)
        .arg(upstream)
        .current_dir(upstream)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .stdin(Stdio::piped())
        .stdout(log.try_clone()?)
        .stderr(log);
    if let Some(folder) = python.parent() {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let paths = std::env::join_paths(
            std::iter::once(folder.to_owned()).chain(std::env::split_paths(&path)),
        );
        command.env("PATH", paths.map_err(io::Error::other)?);
    }
    platform::configure(&mut command);
    let mut child = command.spawn()?;
    let tree = match platform::Tree::attach(&child) {
        Ok(tree) => tree,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
    };
    let start = child.stdin.take().expect("piped stdin").write_all(b"\n");
    if let Err(error) = start {
        drop(tree);
        let _ = child.wait();
        return Err(error);
    }

    loop {
        if let Some(status) = child.try_wait()? {
            return if status.success() {
                Ok(Outcome::Completed)
            } else {
                Err(io::Error::other(format!(
                    "Training stage exited with {status}. See the job log."
                )))
            };
        }
        if cancel.load(Ordering::Relaxed) {
            drop(tree);
            child.wait()?;
            return Ok(Outcome::Cancelled);
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}
