### HyperlightSurrogate

`hyperlight_surrogate.exe` is a tiny Rust application we use to create multiple virtual machine (VM) partitions per process when running on Windows with the Windows Hypervisor Platform (WHP, e-g Hyper-V). This binary has no functionality. Its purpose is to provide a running process into which memory will be mapped via the `WHvMapGpaRange2` Windows API. Hyperlight does this memory mapping to pass parameters into, and fetch return values out of, a given VM partition.

> Note: The use of surrogates is a temporary workaround on Windows until WHP allows us to create more than one partition per running process.

These surrogate processes are managed by the host via [surrogate_process_manager](../src/hyperlight_host/src/hypervisor/surrogate_process_manager.rs), which spawns surrogates lazily on demand by default (`HYPERLIGHT_INITIAL_SURROGATES` defaults to `0`). Set `HYPERLIGHT_INITIAL_SURROGATES` to pre-create an initial pool at startup. Additional processes are created on demand up to a configurable maximum (`HYPERLIGHT_MAX_SURROGATES`, defaulting to `512` on x86-64 and `64` on AArch64). Once the maximum is reached, callers block until a process returns to the pool.

> **Note:** `HYPERLIGHT_MAX_SURROGATES` is authoritative. When `HYPERLIGHT_INITIAL_SURROGATES` exceeds `HYPERLIGHT_MAX_SURROGATES`, the initial count is clamped to the maximum.

`hyperlight_surrogate.exe` gets built during `hyperlight-host`'s build script, gets embedded into the `hyperlight-host` Rust library via [rust-embed](https://crates.io/crates/rust-embed), and is extracted at runtime, by default next to the executable, when the surrogate process manager is initialized. The extracted filename includes a short BLAKE3 hash of the binary content (e.g., `hyperlight_surrogate_a1b2c3d4.exe`) so that multiple hyperlight versions can coexist without file-deletion races.

Set `HYPERLIGHT_SURROGATE_EXTRACT_DIR` before creating the first sandbox to choose the extraction directory. The directory must exist and allow writing and running the surrogate executable. Relative paths are resolved when the manager initializes. Initialization failures are logged, and sandbox creation fails.
