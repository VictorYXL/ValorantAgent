"""Save a single readable Git patch per experiment."""

from pathlib import Path
import subprocess


def snapshot(root=Path(__file__).resolve().parents[1]):
    def git(*args, diff=False):
        result = subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=root, timeout=15,
            stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if not (diff and result.returncode == 1):
            result.check_returncode()
        return result.stdout

    try:
        if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != root:
            raise ValueError("Expected a Git checkout at the project root")
        commit = git("rev-parse", "HEAD").strip()
        options = ("--binary", "--no-ext-diff", "--no-textconv", "--no-color",
                   "--src-prefix=a/", "--dst-prefix=b/")
        header = [b"commit " + commit + b"\n"]
        patches = [git("diff", *options, commit.decode(), "--")]
        for name in git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"):
            if not name:
                continue
            path = root / name
            if (not path.is_file() or path.resolve() != path
                    or path.name.lower().startswith((".env", "id_rsa", "id_ed25519"))
                    or path.suffix.lower() in {".key", ".pem", ".p12", ".pfx"}
                    or path.stat().st_size > 8 * 1024**2):
                header.append(f"Skipped: {name!r}\n".encode())
                continue
            patches.append(git("diff", "--no-index", *options, "--", "/dev/null", name, diff=True))
        return b"".join(header + [b"\n"] + patches)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Repo snapshot unavailable: {exc}", flush=True)
        return None


def attach(log, captured):
    path = log.folder / "repo.patch"
    if captured is not None and not path.exists():
        try:
            path.write_bytes(captured)
        except OSError as exc:
            print(f"Cannot save repo.patch: {exc}", flush=True)
