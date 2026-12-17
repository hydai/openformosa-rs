fn main() {
    println!("cargo:rerun-if-changed=src/flash/spectrum.cpp");
    println!("cargo:rerun-if-changed=vendor/pocketfft/pocketfft_hdronly.h");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .file("src/flash/spectrum.cpp")
            .include("vendor/pocketfft")
            // Match the contraction boundary used in the pinned arm64 PyTorch wheel.
            .flag("-ffp-contract=on")
            .compile("openformosa_spectrum");
    }
}
