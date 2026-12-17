fn main() {
    if std::env::var_os("CARGO_FEATURE_OCR").is_some() {
        build_ocr();
    }
    println!("cargo:rerun-if-changed=src/flash/spectrum.cpp");
    println!("cargo:rerun-if-changed=vendor/pocketfft/pocketfft_hdronly.h");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=src/bluemagpie/noise.mm");
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .file("src/bluemagpie/noise.mm")
            .flag("-fobjc-arc")
            .flag("-fobjc-arc-exceptions")
            .compile("openformosa_noise");
        for framework in [
            "Foundation",
            "Metal",
            "MetalPerformanceShaders",
            "MetalPerformanceShadersGraph",
        ] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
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

fn build_ocr() {
    println!("cargo:rerun-if-changed=src/sikadeer/image.cpp");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    let query = |name| {
        let out = std::process::Command::new("pkg-config")
            .args([name, "opencv5"])
            .output()
            .expect("OCR requires pkg-config for OpenCV 5");
        assert!(
            out.status.success(),
            "OCR requires OpenCV 5 development files (opencv5.pc)"
        );
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    };
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("src/sikadeer/image.cpp")
        .include(query("--variable=includedir"))
        .compile("openformosa_image");
    println!(
        "cargo:rustc-link-search=native={}",
        query("--variable=libdir")
    );
    for lib in ["imgcodecs", "imgproc", "core"] {
        println!("cargo:rustc-link-lib=opencv_{lib}");
    }
}
