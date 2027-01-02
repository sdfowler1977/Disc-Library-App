//! A process may cross an integration boundary only into a workspace
//! executable. Check the launch site even if the caller supplies a computed
//! filename, builds a shell string or hides the launch in a helper.
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

fn tokens(src: &str) -> Vec<&str> {
    let mut t = Vec::new();
    let mut i = 0;
    let b = src.as_bytes();
    while i < b.len() {
        let start = i;
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"//") {
            i += b[i..].iter().position(|x| *x == 10).unwrap_or(b.len() - i);
            continue;
        }
        if b[i..].starts_with(b"/*") {
            let mut depth = 1;
            i += 2;
            while depth > 0 && i < b.len() {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b[i] == b'r' {
            let mut j = i + 1;
            while b.get(j) == Some(&b'#') {
                j += 1;
            }
            if b.get(j) == Some(&b'"') {
                let end = format!("\"{}", "#".repeat(j - i - 1));
                i = src[j + 1..]
                    .find(&end)
                    .map_or(b.len(), |n| j + 1 + n + end.len());
                t.push(&src[start..i]);
                continue;
            }
        }
        if b[i] == b'"' || (b[i] == 39 && (b.get(i + 2) == Some(&39) || b.get(i + 1) == Some(&92)))
        {
            let quote = b[i];
            i += 1;
            while i < b.len() {
                let c = b[i];
                i += 1;
                if c == 92 {
                    i = (i + 1).min(b.len());
                } else if c == quote {
                    break;
                }
            }
        } else if b[i].is_ascii_alphanumeric() || b[i] == 95 {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == 95) {
                i += 1;
            }
        } else {
            i += src[i..].chars().next().unwrap().len_utf8();
        }
        t.push(&src[start..i]);
    }
    t
}

fn argument<'a>(t: &'a [&'a str]) -> &'a [&'a str] {
    let mut depth = 0;
    for (i, v) in t.iter().enumerate() {
        match *v {
            ")" | "]" | "}" | "," if depth == 0 => return &t[..i],
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            _ => {}
        }
    }
    t
}

fn owned(expr: &str) -> bool {
    let s = expr.trim_start_matches('&');
    let app = r#"env!("CARGO_BIN_EXE_disc-library")"#;
    s == app
        || s == format!("Path::new({app})")
        || s == format!("std::path::Path::new({app})")
        || s == format!("PathBuf::from({app})")
        || s == format!("{app}.into()")
        || ["std::env::current_exe()", "env::current_exe()"]
            .iter()
            .any(|base| {
                s.strip_prefix(base).is_some_and(|suffix| {
                    suffix == ".unwrap()"
                        || suffix == ".msg()?"
                        || suffix == "?"
                        || suffix.starts_with(".expect(")
                            && suffix.ends_with(')')
                            && tokens(suffix).len() == 5
                })
            })
}

fn trusted(t: &[&str], i: usize, arg: &[&str]) -> bool {
    let expr = arg.concat();
    if owned(&expr) {
        return true;
    }
    let name = expr.trim_start_matches('&');
    if matches!(name, "binary()" | "bin_path()") {
        return t.windows(4).enumerate().any(|(j, a)| {
            if a != ["fn", name.trim_end_matches("()"), "(", ")"] {
                return false;
            }
            let mut body = t[j..]
                .iter()
                .skip_while(|v| **v != "{")
                .skip(1)
                .take_while(|v| **v != "}");
            owned(&body.by_ref().copied().collect::<String>())
        });
    }
    if matches!(
        name,
        "Path::new(binary())"
            | "std::path::Path::new(binary())"
            | "PathBuf::from(binary())"
            | "Path::new(bin_path())"
            | "std::path::Path::new(bin_path())"
            | "PathBuf::from(bin_path())"
    ) {
        let helper = if name.contains("bin_path()") {
            "bin_path()"
        } else {
            "binary()"
        };
        return trusted(t, i, &[helper]);
    }
    if matches!(
        name,
        "workspace_binary::verified(bin)"
            | "workspace_binary::verified(binary)"
            | "workspace_binary::verified(&copied_bin)"
    ) && t.windows(7).any(|w| {
        w == [
            "path",
            "=",
            "\"support/workspace_binary.rs\"",
            "]",
            "mod",
            "workspace_binary",
            ";",
        ]
    }) {
        return true;
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return false;
    }
    let start = t[..i].iter().rposition(|x| *x == "fn").unwrap_or(0);
    let scope = &t[start..i];
    let mut aliases = BTreeSet::new();
    for (j, x) in scope.iter().enumerate() {
        if *x == "let" && j + 3 < scope.len() {
            let var = scope[j + 1];
            if var == "mut" {
                aliases.remove(scope[j + 2]);
                continue;
            }
            let Some(end) = scope[j..].iter().position(|s| *s == ";") else {
                continue;
            };
            let stmt = &scope[j..j + end];
            if let Some(k) = stmt.iter().position(|s| *s == "=") {
                let value = stmt[k + 1..].concat();
                if owned(&value)
                    || (matches!(value.as_str(), "binary()" | "bin_path()")
                        && trusted(t, i, &[&value]))
                    || (matches!(
                        value.as_str(),
                        "Path::new(binary())"
                            | "std::path::Path::new(binary())"
                            | "PathBuf::from(binary())"
                            | "Path::new(bin_path())"
                            | "std::path::Path::new(bin_path())"
                            | "PathBuf::from(bin_path())"
                    ) && trusted(
                        t,
                        i,
                        &[if value.contains("bin_path()") {
                            "bin_path()"
                        } else {
                            "binary()"
                        }],
                    ))
                {
                    aliases.insert(var);
                } else {
                    aliases.remove(var);
                }
            }
        }
        if *x == "copy"
            && j >= 3
            && scope[j - 3..j] == ["fs", ":", ":"]
            && scope.get(j + 1) == Some(&"(")
        {
            let first = argument(&scope[j + 2..]);
            let second = argument(scope.get(j + 3 + first.len()..).unwrap_or_default());
            let after = j + 3 + first.len() + second.len();
            if !matches!(
                scope.get(after..after + 4),
                Some([")", ".", "unwrap" | "expect", "("])
            ) || !matches!(second, ["&", _])
            {
                continue;
            }
            if owned(&first.concat())
                || aliases.contains(first.concat().trim_start_matches('&'))
                || first.concat() == "binary()" && trusted(t, i, first)
                || first == ["BIN"]
                    && t.windows(12).any(|w| {
                        w.concat()
                            .starts_with(r#"constBIN:&str=env!("CARGO_BIN_EXE_disc-library")"#)
                    })
            {
                let dst = second.last().copied().unwrap_or("");
                aliases.insert(dst);
            }
        }
    }
    aliases.contains(name)
        || t.windows(2).enumerate().any(|(j, a)| {
            if a != ["const", name] {
                return false;
            }
            let stmt = t[j..]
                .iter()
                .take_while(|v| **v != ";")
                .copied()
                .collect::<String>();
            stmt.split_once('=').is_some_and(|(_, v)| owned(v))
        })
}

fn violations(src: &str) -> Vec<String> {
    if ![
        "Command",
        "popen",
        "exec",
        "spawn",
        "system",
        "Process",
        "ShellExecute",
        "WinExec",
    ]
    .iter()
    .any(|s| src.contains(s))
    {
        return Vec::new();
    }
    let raw = tokens(src);
    let t: Vec<_> = raw
        .iter()
        .enumerate()
        .filter_map(|(i, &token)| {
            if (token == "r" && raw.get(i + 1) == Some(&"#"))
                || (token == "#" && i > 0 && raw[i - 1] == "r")
            {
                None
            } else {
                Some(token)
            }
        })
        .collect();
    let mut names = BTreeSet::from(["Command"]);
    for a in t.windows(3) {
        if names.contains(a[0]) && a[1] == "as" {
            names.insert(a[2]);
        }
        if a[1] == "=" && names.contains(a[2]) {
            names.insert(a[0]);
        }
    }
    // Resolve qualified type aliases even when declarations are out of order.
    loop {
        let previous = names.len();
        for (i, a) in t.windows(3).enumerate() {
            if a[0] == "type" && a[2] == "=" {
                let path = t[i + 3..].iter().take_while(|&&s| s != ";").last();
                if path.is_some_and(|p| names.contains(p)) {
                    names.insert(a[1]);
                }
            }
            if names.contains(a[0]) && a[1] == "as" {
                names.insert(a[2]);
            }
        }
        if names.len() == previous {
            break;
        }
    }
    let mut errors = vec![];
    for (i, v) in t.iter().enumerate() {
        let end = i + 1 + usize::from(t.get(i + 1) == Some(&">"));
        if names.contains(v) && t[end..].starts_with(&[":", ":", "new"]) {
            if t.get(end + 3) != Some(&"(") {
                errors.push("indirect process constructor".into());
                continue;
            }
            let arg = argument(&t[end + 4..]);
            if !trusted(&t, i, arg) {
                errors.push(format!("unverified executable {}", arg.concat()));
            }
        }
        if *v == "system"
            && (i >= 1 && t[i - 1] == "fn" || i >= 3 && matches!(t[i - 3], "ParseBudget" | "Self"))
        {
            continue;
        }
        if matches!(
            *v,
            "system"
                | "popen"
                | "execv"
                | "execve"
                | "execvp"
                | "execl"
                | "execlp"
                | "posix_spawn"
                | "posix_spawnp"
                | "CreateProcessW"
                | "CreateProcessA"
                | "ShellExecuteW"
                | "ShellExecuteA"
                | "WinExec"
                | "ShellExecuteExW"
                | "ShellExecuteExA"
                | "CreateProcessAsUserW"
                | "_popen"
                | "_wpopen"
                | "_wsystem"
                | "execvpe"
                | "execle"
        ) && t.get(i + 1) == Some(&"(")
        {
            errors.push(format!("raw process invocation {v}"));
        }
    }
    errors
}
fn files(p: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(p).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_dir() {
            files(&e.path(), out);
        } else {
            out.push(e.path());
        }
    }
}

#[test]
fn workspace_processes_are_owned() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = vec![];
    for name in ["src", "crates", "tests", "examples", "benches"] {
        let p = root.join(name);
        if p.is_dir() {
            files(&p, &mut paths);
        }
    }
    if root.join("build.rs").is_file() {
        paths.push(root.join("build.rs"));
    }
    let mut errors = vec![];
    for path in paths {
        let rel = path.strip_prefix(root).unwrap();
        match path.extension().and_then(|x| x.to_str()) {
            Some("rs") => {
                for e in violations(&fs::read_to_string(&path).unwrap()) {
                    errors.push(format!("{} {e}", rel.display()));
                }
            }
            Some("sh" | "py" | "bat" | "cmd" | "ps1") => {
                errors.push(format!("{} external script", rel.display()))
            }
            _ => {}
        }
    }
    errors.sort();
    errors.dedup();
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn launch_detection_is_independent_of_program_name() {
    let program = ["ff", "mpeg"].concat();
    let probe = ["ff", "probe"].concat();
    for case in [
        format!("Command::new({program:?}).status()"),
        format!("let bin={probe:?}; Command::new(bin).spawn()"),
        "fn run(x:&str){std::process::Command::new(x).output();}".into(),
        "use std::process::Command as C; C::new(format!(\"{}\",tool))".into(),
        "let make=Command::new;make(tool)".into(),
        r#"let bin=env!("CARGO_BIN_EXE_disc-library"); let mut bin=tool; Command::new(bin)"#.into(),
        r#"copy(env!("CARGO_BIN_EXE_disc-library"),&tool); Command::new(tool)"#.into(),
        "type Runner = std::process::Command; Runner::new(tool)".into(),
        "<std::process::Command>::new(tool)".into(),
        "std::process::r#Command::r#new(tool)".into(),
        "let path=std::env::var(key).unwrap(); Command::new(&path)".into(),
        "fn shell(name:&str){Command::new(name).args(args);} shell(shell_name)".into(),
        "Command::new(\"sh\").args([\"-c\",script])".into(),
        "std::process::Command /* comment */ :: new(concat!(\"media\",\"tool\"))".into(),
        "unsafe { libc::execvp(path,argv) }".into(),
    ] {
        assert!(!violations(&case).is_empty(), "{case}");
    }
    assert!(violations(
        r#"Command::new(env!("CARGO_BIN_EXE_disc-library")); // Command::new(other)"#
    )
    .is_empty());
    assert!(violations(
        r#"fn bin_path() -> &'static str { env!("CARGO_BIN_EXE_disc-library") } fn run() { let exe = Path::new(bin_path()); Command::new(exe).status(); }"#
    )
    .is_empty());
}
