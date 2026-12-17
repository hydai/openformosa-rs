#[cfg(target_os = "macos")]
pub(crate) fn peak_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the supplied struct on success. Darwin reports bytes.
    unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0 {
            Some(usage.assume_init().ru_maxrss as u64)
        } else {
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn peak_rss_bytes() -> Option<u64> {
    None
}
