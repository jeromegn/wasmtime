fn main() {
    offscript_cache_build_key();
    if std::env::var("CARGO_CFG_FUZZING").is_ok() {
        println!("cargo:rustc-cfg=gc_zeal");
    }

    // Pretend that Cranelift has these features. These are injected via the
    // `wasmtime_environ::foreach_builtin_function!` macro so to ensure that we
    // don't get spurious warnings about unused cfg's these are printed out
    // here.
    faux_feature("stack-switching");
    faux_feature("gc");
    faux_feature("gc-copying");
    faux_feature("gc-null");
    faux_feature("gc-drc");
    faux_feature("threads");
    faux_feature("wmemcheck");
    faux_feature("component-model");
    faux_feature("incremental-cache");
}

fn faux_feature(feature: &str) {
    println!("cargo:rustc-check-cfg=cfg(feature, values(\"{feature}\"))");
    println!("cargo:rustc-cfg=feature=\"{feature}\"");
}

// A pre-translation hit cannot rely on CLIF to invalidate generated code after
// compiler/runtime edits. Hash the actual vendored source and build mode, not
// only a manually maintained patch/version: development builds must miss too.
fn offscript_cache_build_key() {
    use sha2::{Digest, Sha256};
    use std::{
        env, fs,
        path::{Path, PathBuf},
        process::Command,
    };
    fn visit(path: &Path, files: &mut Vec<PathBuf>) {
        println!("cargo:rerun-if-changed={}", path.display());
        for entry in fs::read_dir(path).expect("vendored compiler source") {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, files);
            } else if !path
                .extension()
                .is_some_and(|ext| ext == "orig" || ext == "rej")
            {
                files.push(path);
            }
        }
    }
    fn part(hash: &mut Sha256, bytes: &[u8]) {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest.parent().unwrap().parent().unwrap();
    let mut files = Vec::new();
    for name in [
        "crates/wasmtime",
        "crates/environ",
        "crates/cranelift",
        "cranelift/frontend",
        "cranelift/codegen",
    ] {
        let root = repo_root.join(name);
        visit(&root.join("src"), &mut files);
        for name in ["Cargo.toml", "build.rs"] {
            let path = root.join(name);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
                files.push(path);
            }
        }
    }
    files.sort();
    let mut hash = Sha256::new();
    part(&mut hash, b"offscript-native-compiler-build-v1");
    for path in files {
        part(
            &mut hash,
            path.strip_prefix(repo_root)
                .unwrap()
                .to_str()
                .unwrap()
                .as_bytes(),
        );
        part(&mut hash, &fs::read(path).unwrap());
    }
    let mut modes: Vec<_> = env::vars()
        .filter(|(key, _)| key.starts_with("CARGO_FEATURE_") || key.starts_with("CARGO_CFG_"))
        .collect();
    for key in [
        "CARGO_ENCODED_RUSTFLAGS",
        "PROFILE",
        "OPT_LEVEL",
        "DEBUG",
        "TARGET",
        "HOST",
        "RUSTC",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
        modes.push((key.to_owned(), env::var(key).unwrap_or_default()));
    }
    modes.sort();
    for (key, value) in modes {
        part(&mut hash, key.as_bytes());
        // The rustc path can differ across identical toolchain installations.
        if key != "RUSTC" {
            part(&mut hash, value.as_bytes());
        }
    }
    let version = Command::new(env::var_os("RUSTC").unwrap())
        .arg("-vV")
        .output()
        .expect("rustc version");
    assert!(version.status.success());
    part(&mut hash, &version.stdout);
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("offscript-cache-build-key"),
        hash.finalize(),
    )
    .unwrap();
}
