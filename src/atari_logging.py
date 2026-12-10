"""Durable checkpoints, run metadata, and CSV logs recoverable to checkpoint offsets."""

import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from importlib.metadata import distributions
from pathlib import Path

import torch


@contextmanager
def run_lock(directory):
    with (directory / ".lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Run directory is already locked: {directory}") from exc
        yield  # Closing the handle releases the lock, including on process exit.


def atomic_write(path, write):
    temporary = path.with_name(path.name + ".tmp")
    try:
        write(temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def save_torch(path, data, pickle_protocol=2):
    # Use PyTorch's native file writer so large replay storages bypass Python byte copies.
    atomic_write(path, lambda temporary: torch.save(data, temporary, pickle_protocol=pickle_protocol))


def save_json(path, data):
    atomic_write(path, lambda temporary: temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8"))


class CsvLog:
    def __init__(self, files, fields):
        self.files = files
        self.fields = fields

    @classmethod
    @contextmanager
    def open(cls, directory, fields, offsets):
        with ExitStack() as handles:
            if offsets is not None:
                # Validate the entire set before rolling back any file.
                for name in fields:
                    if (directory / f"{name}.csv").stat().st_size < offsets[name]:
                        raise ValueError(f"{name}.csv is shorter than its checkpoint offset")
            files = {}
            for name in fields:
                path = directory / f"{name}.csv"
                file = handles.enter_context(path.open("xb" if offsets is None else "r+b"))
                if offsets is not None:
                    file.seek(offsets[name])
                    file.truncate()
                files[name] = file
            logs = cls(files, fields)
            if offsets is None:
                for name, columns in fields.items():
                    logs.write(name, dict(zip(columns, columns)))
            yield logs

    def write(self, name, values):
        line = io.StringIO(newline="")
        csv.DictWriter(line, fieldnames=self.fields[name]).writerow(values)
        self.files[name].write(line.getvalue().encode("utf-8"))
        self.files[name].flush()

    def sync(self):
        offsets = {}
        for name, file in self.files.items():
            file.flush()
            os.fsync(file.fileno())
            offsets[name] = file.tell()
        return offsets


def command_output(args, cwd=None):
    try:
        return subprocess.check_output(args, cwd=cwd, stderr=subprocess.DEVNULL,
                                       text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit():
    return command_output(["git", "rev-parse", "HEAD"], Path(__file__).resolve().parent)


def metadata(device):
    source_dir = Path(__file__).resolve().parent
    source_files = [source_dir / "dqn.py", *sorted(source_dir.glob("atari_*.py"))]
    gpu = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu = dict(name=properties.name, total_memory=properties.total_memory,
                   capability=list(torch.cuda.get_device_capability(device)),
                   driver_info=command_output(["nvidia-smi", "--query-gpu=driver_version,name",
                                               "--format=csv,noheader"]), cudnn=torch.backends.cudnn.version())
    return dict(
        git_commit=git_commit(),
        git_status=command_output(["git", "status", "--porcelain", "--untracked-files=normal"], source_dir),
        source_sha256={file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in source_files},
        platform=platform.platform(), python=sys.version,
        dependencies=dict(sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])),
        device=str(device), torch_version=torch.__version__, cuda=torch.version.cuda, gpu=gpu,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
