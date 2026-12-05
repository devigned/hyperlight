// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Output {
    Waiting,
    Summary(u8),
    Drained(u8),
    Passed,
}

/// These lines are workload reports, not host observations of page-table state.
pub(super) fn output(bytes: &[u8]) -> Result<Output, &'static str> {
    let mut state = Output::Waiting;
    for raw in bytes.split_inclusive(|&b| b == b'\n') {
        let Some(line) = raw.strip_suffix(b"\n") else {
            if matches!(state, Output::Drained(_) | Output::Passed) {
                return Err("incomplete output after drain");
            }
            break;
        };
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line == b"smptest: PASS" && matches!(state, Output::Drained(_)) {
            state = Output::Passed;
        } else if line == b"poolcycle: drained"
            && let Output::Summary(n) = state
        {
            state = Output::Drained(n);
        } else if state == Output::Waiting
            && let Some(n) = line
                .strip_prefix(b"poolcycle: mapped=")
                .and_then(|v| v.strip_suffix(b" rollback=1 ack=1 reused=1 pruned=1"))
        {
            let n = std::str::from_utf8(n)
                .ok()
                .and_then(|s| {
                    let value = s.parse::<u8>().ok()?;
                    ((4..=63).contains(&value) && s == value.to_string()).then_some(value)
                })
                .ok_or("invalid mapped count")?;
            state = Output::Summary(n);
        } else if line.starts_with(b"poolcycle:") || line == b"smptest: PASS" {
            return Err("unexpected lifecycle line");
        }
    }
    Ok(state)
}

#[test]
fn requires_one_ordered_summary_drain_and_pass() {
    let summary = "poolcycle: mapped=63 rollback=1 ack=1 reused=1 pruned=1\r\n";
    let drained = format!("{summary}poolcycle: drained\n");
    assert_eq!(output(drained.as_bytes()), Ok(Output::Drained(63)));
    assert_eq!(
        output(format!("{drained}smptest: PASS\n").as_bytes()),
        Ok(Output::Passed)
    );
    for invalid in [
        format!("{summary}{drained}"),
        format!("{drained}partial"),
        format!("{summary}smptest: PASS\n"),
        drained.replace("63", "64"),
        drained.replace("63", "3"),
        drained.replace("ack=1", "ack=0"),
    ] {
        assert!(output(invalid.as_bytes()).is_err());
    }
}
