# Reviewed native OCCT source

The three previously maintained overlays are incorporated in the pinned native revision. All three reverse-apply checks succeeded on the new unmodified submodule. The source manifest records the resulting files. The immutable builder image was checked against the submodule's src, adm and CMakeLists.txt; there were no differences.

Future gitlink changes require review of the native source, updated checksums, a reviewed builder digest, and a regenerated WASI guest. See the [native builder provenance record](https://app.notion.com/p/421f74be90208159bcdce02f50782dd0).
