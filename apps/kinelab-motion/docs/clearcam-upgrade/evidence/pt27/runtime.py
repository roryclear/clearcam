"""PT 27 paired PT 09 rerun. Windows, py3 + PT 09 psutil, Node 24, isolated Chrome."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
REL = Path('apps/kinelab-motion')
APP = ROOT / REL
PT09 = HERE.parent / 'pt09'
PIN = '821149313e5560cabda9fed4fbf25b347111b7e2'
CANDIDATE = '97df86252195ea5129297de734c7ccc6637e2954'
ORIGINS = {'pin': 'http://127.0.0.1:4734', 'post': 'http://127.0.0.1:4731'}
GIT = os.environ.get('BENCH_GIT', 'git.exe')
NODE = os.environ.get('BENCH_NODE', 'node.exe')
CLIP = [NODE, APP / 'bench/phase2-browser.mjs', 'chromium']
CHROME = Path('C:/Program Files/Google/Chrome/Application/chrome.exe')
CHROME_HASHES = {'chrome.exe': 'b0e30c8a3b531dee8f5688da8dac56c8d3beef311d45ad4f304830f47dfc6ce7',
                 '158.0.8127.108/chrome.dll': 'b28afe12b30bc13f4b19ec63d37b3110e764221a7a231d0bee7c2f741b8c5e18'}
FIXTURE_HASHES = {'avatar.webm': '1d8b0db0c415b096fab1829b270205a7270989376e9b0ab2f50d5963e5938b7c',
                  'avatar.y4m': 'aa09643b36b8a41128c752c0b2cfcefdae5d9e043746d01c389f769fef43b635',
                  'clip.json': 'be067ed65586162ba88d3439243a77fed76c130c5696ec27fb091901b860a31b',
                  'live.json': '2e2d2d5dfd1823c9363570b0d6a6d5aef12fd81c3c1b732c3cbbcf197ed6d035'}


def args(*values):
    return [os.fspath(value) for value in values]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def await_http(url, proc):
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError(f'Process exited {proc.returncode} before reaching {url}')
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                return response.status, response.read()
        except OSError:
            time.sleep(0.15)
    raise RuntimeError(f'HTTP probe failed: {url}')


def reap(proc):
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=10)


def main(phase, fixture, output):
    if phase not in ('cpu', 'gpu'):
        raise ValueError('phase must be cpu or gpu')
    assert subprocess.check_output([GIT, 'branch', '--show-current'], cwd=ROOT, text=True).strip() == 'clearcam-pt-upgrade'
    checked_out = subprocess.check_output([GIT, 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    assert subprocess.run([GIT, 'diff', '--quiet', CANDIDATE, '--', REL.as_posix(), ':(exclude)apps/kinelab-motion/docs'], cwd=ROOT).returncode == 0
    for name, expected in CHROME_HASHES.items():
        assert digest(CHROME.parent / name) == expected, f'Chrome hash mismatch: {name}'
    for name, expected in FIXTURE_HASHES.items():
        assert digest(fixture / name) == expected, f'Fixture hash mismatch: {name}'
    for port in (4731, 4734, 4732):
        with socket.socket() as probe:
            assert probe.connect_ex(('127.0.0.1', port)) != 0, f'Port {port} already in use'
    os.environ.pop('KINELAB_BROWSER_PID', None)  # Windows: use the PT 09 external sampler; no Linux PSS.
    output.mkdir()
    pin = output / 'pin'
    with (output / 'pin.tar').open('wb') as archive:
        subprocess.run([GIT, 'archive', PIN, REL.as_posix()], cwd=ROOT, stdout=archive, check=True)
    with tarfile.open(output / 'pin.tar') as archive:
        archive.extractall(pin, filter='data')
    work_fixture = output / 'fixture'
    shutil.copytree(fixture, work_fixture, ignore=shutil.ignore_patterns(*(p.name for p in fixture.iterdir() if p.name not in FIXTURE_HASHES)))
    manifests = []
    for i, case in enumerate(json.loads((work_fixture / 'clip.json').read_text(encoding='utf-8')), 1):
        manifest = work_fixture / f'case-{i}.json'
        manifest.write_text(json.dumps([case]) + '\n', encoding='utf-8')
        manifests.append(manifest)
    metadata = {'pin': PIN, 'candidateApp': CANDIDATE, 'checkout': checked_out, 'fixtureSha256': FIXTURE_HASHES,
                'chromeSha256': CHROME_HASHES, 'origins': ORIGINS, 'phase': phase, 'commands': [], 'http': {}, 'exit': None}
    records = output / 'run.json'

    def save():
        records.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')

    with ExitStack() as stack:
        def launch(name, *command):
            log = stack.enter_context((output / f'{name}.log').open('wb'))
            proc = subprocess.Popen(args(*command), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(reap, proc)
            metadata[name] = {'command': args(*command)}
            return proc

        def run(label, command, expected=0):
            command = args(*command)
            print(label, flush=True)
            with (output / f'{label}.log').open('wb') as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            metadata['commands'].append({'label': label, 'argv': command, 'exit': result.returncode, 'expected': expected})
            save()
            if result.returncode != expected:
                raise RuntimeError(f'{label} exited {result.returncode}; see {label}.log')

        try:
            for side, folder in [('post', APP), ('pin', pin / REL)]:
                server = launch(f'server-{side}', sys.executable, '-u', folder / 'serve.py', ORIGINS[side].rsplit(':', 1)[1])
                for page in ('/', '/bench/clip-runner.html'):
                    url = ORIGINS[side] + page
                    status, _ = await_http(url, server)
                    assert status == 200
                    metadata['http'][url] = status
            common = ['--disable-extensions', '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
                      '--autoplay-policy=no-user-gesture-required', '--window-size=1440,900', '--remote-debugging-address=127.0.0.1',
                      '--remote-debugging-port=4732', f'--user-data-dir={output / "chrome-profile"}']
            options = ['--headless=new', '--disable-gpu', *common, 'about:blank'] if phase == 'cpu' else [
                '--enable-automation', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding',
                '--disable-background-timer-throttling', *common, '--use-fake-ui-for-media-stream',
                '--use-fake-device-for-media-stream', f'--use-file-for-fake-video-capture={work_fixture / "avatar.y4m"}',
                ORIGINS['post'] + '/bench/clip-runner.html']
            browser = launch('chrome', CHROME, *options)
            status, response = await_http('http://127.0.0.1:4732/json/version', browser)
            version = json.loads(response)
            assert status == 200 and version['Browser'] == 'Chrome/158.0.8127.108'
            assert version['V8-Version'] == '15.8.62.84' and version['Protocol-Version'] == '1.3'
            assert ('HeadlessChrome/' in version['User-Agent']) == (phase == 'cpu')
            metadata['browser'] = {k: v for k, v in version.items() if k != 'webSocketDebuggerUrl'}
            sampler = [sys.executable, PT09 / 'sample-host.py']
            if phase == 'cpu':
                for side in ORIGINS:
                    warm = output / f'warm-{side}.json'
                    run(f'warm-{side}', [*CLIP, 'clip', work_fixture / 'clip.json', warm, ORIGINS[side]])
                    legacy = output / f'legacy-{side}.json'
                    run(f'legacy-{side}', [*CLIP, 'live', work_fixture / 'live.json', legacy, ORIGINS[side]], expected=1)
                    rows = json.loads(legacy.read_text(encoding='utf-8'))['cases']
                    assert rows and all('Missing live timing API.' in row.get('error', '') for row in rows)
                for i, manifest in enumerate(manifests, 1):
                    for side in (('pin', 'post') if i % 2 else ('post', 'pin')):
                        label = f'{i}-{side}'
                        run(label, [*sampler, output / f'{label}-host.json', str(browser.pid), *CLIP, 'clip', manifest,
                                    output / f'{label}.json', ORIGINS[side]])
            else:
                run('paired-live', [*sampler, output / 'live-host.json', str(browser.pid), NODE, HERE / 'live.mjs', output / 'live.json'])
            metadata['exit'] = 0
        except BaseException as e:
            metadata['exit'] = 1
            metadata['error'] = str(e)
            raise
        finally:
            save()


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
