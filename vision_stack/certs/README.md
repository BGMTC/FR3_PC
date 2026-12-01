# Certificates

Developers must export the approved MTC / Fortinet root certificates from the
Windows certificate store and place the exported public certificate files into
this `certs/` directory before building or running the project in a container.

Requirements and notes:

- Export only the public root certificates (no private keys).
- Export from the Windows Certificate Store (run `mmc.exe` -> File → Add/Remove
  Snap-in → `Certificates` → choose `Computer account` or `My user account` as
  appropriate). Look under **Trusted Root Certification Authorities →
  Certificates** for the MTC/Fortinet root entries.
- Use the Certificate Export Wizard (right-click → All Tasks → Export) and
  choose Base-64 encoded (.crt).
- Save the exported files into this directory (e.g. `certs/mtc-root-ca.crt`).
  The repository `.gitignore` excludes `*.crt` and `*.cer` so the exported files
  will not be committed accidentally.
- Do not export or add any private keys or PFX files to the repository.

If you already have the certificates in another project (for example
`c:\dev\universal-trigger\certs`), copy the `.crt` files into this folder:

```powershell
Copy-Item c:\dev\universal-trigger\certs\*.crt c:\dev\safran-vision\vision_stack\certs\
```

If you need assistance locating the correct root certificate entry, ask your
security or IT team for the approved MTC/Fortinet root certificate thumbprints.
