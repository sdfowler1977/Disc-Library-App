//! QNN provider negotiation over the provider list a loaded library
//! exposes. Selection is version negotiation, not position: every provider
//! the DLL returns is inspected and the highest compatible HTP provider
//! wins, so a library shipping several backends or several interface
//! generations still resolves to the one this graph layer speaks.

/// QNN backend IDs. Six is the HTP backend; zero is the SDK's null id,
/// which the interface contract allows only when a library exposes exactly
/// one provider.
const HTP_BACKEND_ID: u32 = 6;
const SINGLE_PROVIDER_BACKEND_ID: u32 = 0;
/// The core API major version this graph layer speaks.
const CORE_API_MAJOR: u32 = 2;

/// One provider's stable header, copied out of the provider table before
/// selection so the choice can be made and tested independently of the
/// live library.
#[derive(Clone, Copy)]
pub(super) struct Header {
    pub(super) backend_id: u32,
    pub(super) versions: [u32; 6],
}

/// A candidate provider with its position in the list the DLL returned.
pub(super) struct Candidate {
    pub(super) index: usize,
    pub(super) header: Header,
}

/// Choose the highest compatible HTP provider: backend six, or backend
/// zero when the DLL reported exactly one provider, with a core API major
/// of two. Among those, the highest core minor and patch beats any backend
/// build, then the backend major, minor and patch, so a higher core API
/// generation always wins. Ties keep the first provider the DLL listed.
/// Returns the winner's position in the DLL's provider list, which may
/// differ from its position in `candidates` when the table contains NULLs.
/// `reported` is the provider count the DLL stated, which may exceed the
/// number of live entries.
pub(super) fn negotiate(candidates: &[Candidate], reported: u32) -> Option<usize> {
    let mut best: Option<(usize, [u32; 5])> = None;
    for candidate in candidates {
        let header = &candidate.header;
        let compatible = header.backend_id == HTP_BACKEND_ID
            || (header.backend_id == SINGLE_PROVIDER_BACKEND_ID && reported == 1);
        if !compatible || header.versions[0] != CORE_API_MAJOR {
            continue;
        }
        let key = [
            header.versions[1],
            header.versions[2],
            header.versions[3],
            header.versions[4],
            header.versions[5],
        ];
        match best {
            Some((_, current)) if key <= current => {}
            _ => best = Some((candidate.index, key)),
        }
    }
    best.map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(index: usize, backend_id: u32, versions: [u32; 6]) -> Candidate {
        Candidate {
            index,
            header: Header {
                backend_id,
                versions,
            },
        }
    }

    #[test]
    fn selects_the_highest_compatible_core_two_provider() {
        let candidates = [
            candidate(0, 6, [2, 0, 0, 1, 8, 0]),
            candidate(1, 6, [2, 40, 1, 2, 51, 0]),
            candidate(2, 6, [2, 12, 0, 2, 20, 0]),
        ];
        assert_eq!(negotiate(&candidates, 3), Some(1));
    }

    #[test]
    fn core_minor_beats_backend_build() {
        let candidates = [
            candidate(0, 6, [2, 1, 0, 1, 0, 0]),
            candidate(1, 6, [2, 0, 5, 2, 9, 0]),
        ];
        assert_eq!(negotiate(&candidates, 2), Some(0));
    }

    #[test]
    fn backend_build_breaks_core_ties() {
        let candidates = [
            candidate(0, 6, [2, 40, 0, 2, 51, 0]),
            candidate(1, 6, [2, 40, 0, 3, 2, 0]),
        ];
        assert_eq!(negotiate(&candidates, 2), Some(1));
    }

    #[test]
    fn version_components_compare_numerically() {
        let candidates = [
            candidate(0, 6, [2, 239, 0, 2, 51, 0]),
            candidate(1, 6, [2, 40, 0, 2, 51, 0]),
        ];
        assert_eq!(negotiate(&candidates, 2), Some(0));
    }

    #[test]
    fn rejects_incompatible_core_major_versions() {
        let candidates = [
            candidate(0, 6, [1, 8, 0, 1, 8, 0]),
            candidate(1, 6, [3, 0, 0, 2, 51, 0]),
        ];
        assert_eq!(negotiate(&candidates, 2), None);
    }

    #[test]
    fn rejects_non_htp_backends() {
        let candidates = [
            candidate(0, 3, [2, 0, 0, 1, 0, 0]),
            candidate(1, 4, [2, 0, 0, 1, 0, 0]),
            candidate(2, 5, [2, 0, 0, 1, 0, 0]),
        ];
        assert_eq!(negotiate(&candidates, 3), None);
    }

    #[test]
    fn single_provider_null_id_is_accepted() {
        let candidates = [candidate(0, 0, [2, 0, 0, 2, 51, 0])];
        assert_eq!(negotiate(&candidates, 1), Some(0));
    }

    #[test]
    fn null_id_among_many_is_rejected() {
        let candidates = [
            candidate(0, 0, [2, 0, 0, 2, 51, 0]),
            candidate(1, 0, [2, 0, 0, 2, 51, 0]),
        ];
        assert_eq!(negotiate(&candidates, 2), None);
    }

    #[test]
    fn null_table_entry_does_not_block_htp_selection() {
        // The DLL reported two providers but the first table entry is
        // NULL; the live HTP entry still selects, and the returned index
        // is the provider's position in the DLL's own list.
        let candidates = [candidate(1, 6, [2, 40, 0, 2, 51, 0])];
        assert_eq!(negotiate(&candidates, 2), Some(1));
    }

    #[test]
    fn empty_provider_list_has_no_selection() {
        assert_eq!(negotiate(&[], 0), None);
    }

    #[test]
    fn tie_keeps_the_first_listed_provider() {
        let candidates = [
            candidate(0, 6, [2, 40, 0, 2, 51, 0]),
            candidate(1, 6, [2, 40, 0, 2, 51, 0]),
        ];
        assert_eq!(negotiate(&candidates, 2), Some(0));
    }
}
