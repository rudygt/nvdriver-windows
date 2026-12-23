//! Keep adapter selection independent of the order in which WDDM opens handles.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Options {
    pub list_only: bool,
    pub device: Option<u32>,
}

impl Options {
    pub fn parse<'a>(mut args: impl Iterator<Item = &'a str>) -> Result<Self, String> {
        let mut opts = Self::default();
        while let Some(flag) = args.next() {
            match flag {
                "--list-adapters" if !opts.list_only => opts.list_only = true,
                "--pci-id" if opts.device.is_none() => {
                    let bad_id = "expected an NVIDIA PCI ID such as 10de:1b80";
                    let (vendor, device) =
                        args.next().and_then(|s| s.split_once(':')).ok_or(bad_id)?;
                    if !vendor.eq_ignore_ascii_case("10de")
                        || device.len() != 4
                        || !device.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        return Err(bad_id.into());
                    }
                    opts.device = Some(u32::from_str_radix(device, 16).map_err(|_| bad_id)?);
                }
                _ => return Err(format!("unknown or repeated option {flag}")),
            }
        }
        Ok(opts)
    }

    /// Return the original enumeration index. Unknown IDs prevent proving uniqueness.
    pub fn select(&self, ids: &[Option<(u32, u32)>]) -> Result<Option<usize>, String> {
        if self.list_only && self.device.is_none() {
            return Ok(None);
        }
        if ids.iter().any(Option::is_none) {
            return Err("incomplete WDDM inventory, cannot select an adapter".into());
        }
        let mut matches = ids.iter().enumerate().filter_map(|(index, id)| match *id {
            Some((0x10de, dev)) if self.device.is_none_or(|want| dev == want) => Some(index),
            _ => None,
        });
        let name = self
            .device
            .map_or_else(|| "NVIDIA".into(), |dev| format!("10de:{dev:04x}"));
        match (matches.next(), matches.next()) {
            (None, _) => Err(format!("no {name} WDDM adapter found")),
            (Some(i), None) => Ok(Some(i)),
            _ => Err(format!(
                "multiple {name} WDDM adapters, refusing ambiguous selection"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GTX: Option<(u32, u32)> = Some((0x10de, 0x1b80));
    const RTX: Option<(u32, u32)> = Some((0x10de, 0x2705));
    const OTHER: Option<(u32, u32)> = Some((0x1002, 0x1b80));

    #[test]
    fn selects_gp104_in_either_order() {
        let opts = Options::parse(["--pci-id", "10DE:1B80"].into_iter()).unwrap();
        assert_eq!(opts.select(&[OTHER, RTX, GTX]), Ok(Some(2)));
        assert_eq!(opts.select(&[GTX, RTX, OTHER]), Ok(Some(0)));
        assert!(opts.select(&[OTHER, RTX]).is_err());
        assert!(opts.select(&[GTX, RTX, GTX]).is_err());
        assert!(opts.select(&[GTX, None]).is_err());
    }

    #[test]
    fn default_requires_one_nvidia_adapter() {
        let opts = Options::default();
        assert_eq!(opts.select(&[OTHER, GTX]), Ok(Some(1)));
        assert!(opts.select(&[GTX, RTX]).is_err());
        assert!(opts.select(&[OTHER]).is_err());
    }

    #[test]
    fn list_can_check_visibility_without_requiring_a_probe() {
        let list = Options::parse(["--list-adapters"].into_iter()).unwrap();
        assert_eq!(list.select(&[GTX, RTX]), Ok(None));
        let check =
            Options::parse(["--list-adapters", "--pci-id", "10de:1b80"].into_iter()).unwrap();
        assert!(check.list_only);
        assert!(check.select(&[RTX]).is_err());
        assert_eq!(check.select(&[GTX, RTX]), Ok(Some(0)));
    }

    #[test]
    fn invalid_arguments_never_choose_the_default_probe() {
        for args in [
            "--list-adapter",
            "--list-adapters --list-adapters",
            "--pci-id",
            "--pci-id 1002:1b80",
            "--pci-id 10de:+180",
            "--pci-id 10de:1b8",
            "--pci-id 10de:1b80 --pci-id 10de:2705",
            "--list-adapters --compare-gb202",
        ] {
            assert!(Options::parse(args.split_whitespace()).is_err(), "{args}");
        }
    }
}
