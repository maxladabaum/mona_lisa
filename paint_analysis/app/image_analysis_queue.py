"""Durable, sequential image/drift pairs with independent tiled checkpoints."""
from copy import deepcopy
import csv
import gc
import json
import os
from pathlib import Path
import re
import tempfile
import time
import traceback
import uuid

from analysis_session import load_analysis_session, save_analysis_session
from tile_checkpoint import checkpoint_lock, check_system_disk_headroom


def read_queue_pairs(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "drift"}.issubset(reader.fieldnames or ()):
            raise ValueError("Queue CSV needs image and drift columns.")
        pairs = []
        for number, row in enumerate(reader, 2):
            if not row.get("image", "").strip() or not row.get("drift", "").strip():
                raise ValueError(f"Queue CSV row {number} needs both an image and a drift file.")
            pairs.append(tuple(str((path.parent / Path(row[key].strip()).expanduser()).resolve())
                               for key in ("image", "drift")))
    return pairs


def validate_pairs(pairs):
    if not pairs:
        raise ValueError("Add at least one localization image and its drift CSV.")
    seen = set()
    for image, drift in pairs:
        image, drift = Path(image).resolve(), Path(drift).resolve()
        if image in seen:
            raise ValueError(f"Image is listed twice: {image}")
        seen.add(image)
        if image.suffix.lower() not in {".csv", ".h5", ".hdf5"}:
            raise ValueError(f"Unsupported localization file: {image}")
        if drift.suffix.lower() != ".csv" or image == drift:
            raise ValueError(f"Choose a separate drift CSV for {image.name}.")
        for path in (image, drift):
            if not path.is_file():
                raise ValueError(f"File does not exist: {path}")


def file_identity(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_json(path, payload):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".queue-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class ImageAnalysisQueue:
    def __init__(self, directory, manifest):
        self.directory = Path(directory)
        self.manifest = manifest

    @classmethod
    def create(cls, parent, pairs, configuration):
        validate_pairs(pairs)
        check_system_disk_headroom()
        directory = Path(tempfile.mkdtemp(prefix="paint-queue-", dir=parent))
        jobs = []
        for index, (image, drift) in enumerate(pairs, 1):
            image, drift = str(Path(image).resolve()), str(Path(drift).resolve())
            stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(image).stem)[:60]
            jobs.append(dict(id=uuid.uuid4().hex, image=image, drift=drift,
                             image_identity=file_identity(image), drift_identity=file_identity(drift),
                             metadata_identity=(file_identity(Path(image).with_suffix(".yaml"))
                                                if Path(image).with_suffix(".yaml").exists() else None),
                             output=f"{index:03d}-{stem}", status="pending", message="Waiting"))
        save_analysis_session(directory / "settings.paintanalysis", deepcopy(configuration))
        result = cls(directory, dict(version=1, jobs=jobs, field_size_nm=configuration.get("field_size_nm")))
        result.save()
        return result

    @classmethod
    def open(cls, directory):
        directory = Path(directory)
        manifest = json.loads((directory / "queue.json").read_text())
        if manifest.get("version") != 1 or not isinstance(manifest.get("jobs"), list):
            raise ValueError("Not a supported image-analysis queue.")
        outputs = set()
        for job in manifest["jobs"]:
            output = job["output"]
            if not output or Path(output).name != output or output in {".", ".."} or output in outputs:
                raise ValueError("Queue contains invalid or duplicate output folders.")
            outputs.add(output)
        return cls(directory, manifest)

    def save(self):
        atomic_json(self.directory / "queue.json", self.manifest)

    def replace_unstarted_pair(self, index, image, drift):
        with checkpoint_lock(self.directory):
            job = self.manifest["jobs"][index]
            if (self.directory / job["output"] / "run.paintanalysis").exists():
                raise ValueError("This image already has a recovery snapshot. Create a new queue to change its input files.")
            pairs = [(j["image"], j["drift"]) for j in self.manifest["jobs"]]
            pairs[index] = (image, drift)
            # Completed images may have been moved; validate the replacement
            # itself and duplicates without requiring old sources to exist.
            validate_pairs([(image, drift)])
            if sum(Path(pair[0]).resolve() == Path(image).resolve() for pair in pairs) != 1:
                raise ValueError("Image is already listed in this queue.")
            metadata = Path(image).with_suffix(".yaml")
            job.update(image=str(Path(image).resolve()), drift=str(Path(drift).resolve()),
                       image_identity=file_identity(image), drift_identity=file_identity(drift),
                       metadata_identity=file_identity(metadata) if metadata.exists() else None,
                       status="pending", message="Updated input pair; waiting", error="")
            self.save()

    def write_summary(self):
        path = self.directory / "summary.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "drift", "status", "class", "count", "tiles", "checkpoint_folder"])
            for job in self.manifest["jobs"]:
                summary = job.get("summary", {})
                for name, count in summary.get("counts", {}).items():
                    writer.writerow([job["image"], job["drift"], job["status"], name, count,
                                     summary.get("tiles", ""), str(self.directory / job["output"])])
        os.replace(temporary, path)
        totals = {}
        completed = 0
        for job in self.manifest["jobs"]:
            if job["status"] != "completed":
                continue
            completed += 1
            for name, count in job.get("summary", {}).get("counts", {}).items():
                totals[name] = totals.get(name, 0) + count
        path = self.directory / "total_counts.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class", "count", "completed_images"])
            writer.writerows((name, count, completed) for name, count in totals.items())
        os.replace(temporary, path)

    def run(self, record_types, prepare, process, stop, notify=lambda *_: None):
        """Callbacks run on a worker; notify must not call Tk directly."""
        with checkpoint_lock(self.directory):
            self.manifest = type(self).open(self.directory).manifest
            configuration = load_analysis_session(self.directory / "settings.paintanalysis", record_types)
            for index, job in enumerate(self.manifest["jobs"]):
                if job["status"] == "completed":
                    continue
                if stop.is_set():
                    return "paused"
                directory = self.directory / job["output"]
                directory.mkdir(exist_ok=True)
                job.update(status="running", message="Preparing image", error="")
                self.save()
                notify(index, deepcopy(job))
                last_report = 0.

                def report(message):
                    nonlocal last_report
                    now = time.monotonic()
                    if now - last_report >= 0.1:
                        last_report = now
                        notify(index, {**job, "message": str(message)})

                try:
                    check_system_disk_headroom()
                    with checkpoint_lock(directory):
                        run_path = directory / "run.paintanalysis"
                        if run_path.exists():
                            report("Loading saved image and drift-corrected coordinates…")
                            run = load_analysis_session(run_path, record_types,
                                                        array_cache_dir=directory / ".resume-cache")
                            if run.get("queue_job_id") != job["id"]:
                                raise ValueError("Image checkpoint belongs to a different queue entry.")
                        else:
                            for key in ("image", "drift"):
                                if file_identity(job[key]) != job[key + "_identity"]:
                                    raise ValueError(f"{key.capitalize()} file changed since queue creation: {job[key]}")
                            metadata = Path(job["image"]).with_suffix(".yaml")
                            current_metadata = file_identity(metadata) if metadata.exists() else None
                            if current_metadata != job.get("metadata_identity"):
                                raise ValueError("Image metadata changed since queue creation. Replace the unstarted pair to use the updated metadata.")
                            run = prepare(deepcopy(job), deepcopy(configuration), report)
                            run["queue_job_id"] = job["id"]
                            run["drift_file"] = job["drift"]
                            report("Saving image snapshot for recovery…")
                            save_analysis_session(run_path, run)
                        if stop.is_set():
                            summary = {"paused": True}
                        else:
                            summary = process(directory, run, stop, report)
                        del run
                    job["summary"] = summary
                    completed_message = ("Complete; fast-opening save failed: " + summary['completed_analysis_save_error']
                                         if summary.get('completed_analysis_save_error') else "Complete")
                    job.update(status="paused" if summary.get("paused") else "completed",
                               message="Paused; tile checkpoints retained" if summary.get("paused") else completed_message)
                    self.save()
                    self.write_summary()
                    notify(index, deepcopy(job))
                    gc.collect()
                    if summary.get("paused"):
                        return "paused"
                except Exception as exc:
                    job.update(status="failed", message=str(exc), error=traceback.format_exc())
                    self.save()
                    notify(index, deepcopy(job))
                    return "failed"
            self.write_summary()
            return "completed"
