// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// All optional Linux audio APIs are resolved by the running process. The
// build host need not have the audio server, its headers or its libraries.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}
