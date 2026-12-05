# ClearCam PT local environment

## Checkout and toolchain

- Checkout: `C:/Users/soren/Projects/clearcam-pt-kanban`
- Origin: `https://github.com/sorensadrgit-art/clearcam.git`
- Local branch: `clearcam-pt-upgrade`
- Baseline before the evidence commit: `821149313e5560cabda9fed4fbf25b347111b7e2`
- `git --version`: `git version 2.56.1.windows.1`
- `node --version`: `v24.23.0` (meets the Node 20+ baseline)
- `python --version`: `Python 3.15.2`

`git clone`, `git cat-file -t` (returned `commit`), and `git switch -c` all exited 0. `git remote get-url origin`, `git branch --show-current`, and `git rev-parse HEAD` matched the values above. The checkout was clean before this note. `git ls-files` confirmed `index.html`, `serve.py`, and 31 tracked `.test.mjs` files under `apps/kinelab-motion/tests/`.

## Serve and test

From the checkout root:

```bash
python apps/kinelab-motion/serve.py 4173
```

Open `http://localhost:4173/` in a browser. The server binds to `127.0.0.1` by default. Browsers treat localhost as a secure context for camera permission; plain HTTP on a LAN IP is not equivalent. Use HTTPS if serving to another device. Stop the development server with Ctrl+C when finished.

```bash
node --test apps/kinelab-motion/tests/*.test.mjs
```

The server uses the Python standard library and the tests use Node's built-in runner. No npm installation or legacy ClearCam NVR service is needed for these commands. `python apps/kinelab-motion/serve.py --help` exited 0 (usage only). Full-suite, HTTP, camera-permission and model checks are tracked separately on the baseline smoke card and were not run for this note.

Keep recordings, participant media and identifying information outside the repository. Use only synthetic, licensed, or explicitly consented samples.
