use std::{fs::File, io::Read, path::Path};

/// Relocation tests must execute the actual bytes Cargo built, even when
/// the copied file has a different name or lives on another filesystem.
pub fn verified(path: &Path) -> &Path {
    let original = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    if path != original {
        let mut actual = File::open(path).unwrap();
        let mut expected = File::open(original).unwrap();
        let mut left = vec![0; 65536];
        let mut right = vec![0; left.len()];
        assert_eq!(
            actual.metadata().unwrap().len(),
            expected.metadata().unwrap().len()
        );
        loop {
            let n = expected.read(&mut left).unwrap();
            if n == 0 {
                break;
            }
            actual.read_exact(&mut right[..n]).unwrap();
            assert!(
                left[..n] == right[..n],
                "relocated executable differs from the application"
            );
        }
    }
    path
}
