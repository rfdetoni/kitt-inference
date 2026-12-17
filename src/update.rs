//! Updates are disabled until this fork has a verified release mechanism.

pub fn run(_check: bool) -> anyhow::Result<()> {
    anyhow::bail!("KITT Inference has no configured verified release; build from the local source")
}

#[cfg(test)]
mod tests {
    #[test]
    fn update_is_unavailable_for_both_modes() {
        for check in [false, true] {
            assert!(super::run(check).unwrap_err().to_string().contains("no configured verified release"));
        }
    }
}
