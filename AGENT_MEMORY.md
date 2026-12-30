# Память PoligonLoot

- Stable baseline: 2.36, tag v2.36 (52fa78f). Windows build, full/small archive and update from 2.35 passed; personal data is preserved.
- TLS reports: 2.35/2.36 distinguish certificate verification from unexpected TLS EOF, keep strict certificate checks and save both images locally if delivery is unconfirmed. Successful control submissions do not establish delivery on other PCs; an affected client still reported TLS EOF. Next evidence: compare a permitted test with and without VPN; then investigate native WinHTTP if necessary. No private images in tests or repository.
- OCR: real known eight captures/37 stacks passed 2.36; do not assume unseen screenshots are fixed. Test exact failing screenshot in isolated LOCALAPPDATA, track false automatic answers, correct names, quantities and omissions. Keep output compact; independent benchmark only when needed.
- Current priority: report transport before extra OCR experiments. Preserve discount/price/UI behavior. Main is normal, release one verified set of application changes; instruction-only edits need no release.
