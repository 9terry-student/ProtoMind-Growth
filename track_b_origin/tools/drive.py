"""Use the existing rclone OAuth configuration with the Google Drive API."""
import base64
import configparser
import hashlib
import json
import os
from pathlib import Path
import time

import requests

API = "https://www.googleapis.com/drive/v3/files"
PARENT = "11l3vsxVjOxhCjvFl8hPDG95otcGvX7Vr"
FOLDER = "ProtoMind-TrackB"
FIELDS = "id,name,parents,size,md5Checksum,webViewLink,mimeType,trashed"


def request(method, url, **kwargs):
    timeout = kwargs.pop("timeout", 60)
    try:
        return requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException:
        raise RuntimeError("DRIVE_NETWORK_ERROR") from None


def checked(response, statuses=(200,)):
    if response.status_code not in statuses:
        raise RuntimeError(f"DRIVE_API_HTTP_{response.status_code}")
    return response.json()


def credentials(kaggle=False):
    if kaggle:
        try:
            from kaggle_secrets import UserSecretsClient
            secret = UserSecretsClient().get_secret("RCLONE_CONF_B64")
            if not secret:
                raise ValueError()
        except Exception:
            raise RuntimeError("KAGGLE_SECRET_UNAVAILABLE") from None
        try:
            raw = base64.b64decode("".join(secret.split()), validate=True).decode("utf-8-sig")
        except (ValueError, UnicodeError):
            raise RuntimeError("KAGGLE_SECRET_FORMAT_INVALID") from None
    else:
        raw = (Path(os.environ["APPDATA"])/"rclone"/"rclone.conf").read_text(encoding="utf-8-sig")
    try:
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(raw)
        remote = parser["gdrive"]
        form = dict(client_id=remote["client_id"], client_secret=remote.get("client_secret", ""),
                    refresh_token=json.loads(remote["token"])["refresh_token"], grant_type="refresh_token")
        if not form["client_id"] or not form["refresh_token"]:
            raise ValueError()
    except (configparser.Error, KeyError, ValueError):
        raise RuntimeError("RCLONE_GDRIVE_CONFIG_INVALID") from None
    response = request("POST", "https://oauth2.googleapis.com/token", data=form)
    if response.status_code != 200:
        raise RuntimeError(f"OAUTH_REFRESH_HTTP_{response.status_code}")
    return {"Authorization": "Bearer "+response.json()["access_token"]}


def metadata(auth, identity):
    return checked(request("GET", f"{API}/{identity}", headers=auth,
                           params={"fields": FIELDS+",capabilities(canAddChildren)"}))


def find(auth, folder, name):
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    listing = checked(request("GET", API, headers=auth, params={
        "q": f"'{folder}' in parents and name = '{escaped}' and trashed = false",
        "fields": f"nextPageToken,files({FIELDS})", "pageSize": 100}))
    if listing.get("nextPageToken") or len(listing["files"]) > 1:
        raise RuntimeError("DRIVE_AMBIGUOUS_NAME")
    return next(iter(listing["files"]), None)


def official_folder(auth, create=False):
    parent = metadata(auth, PARENT)
    if parent["name"] != "ContraMamba-Archive" or parent.get("trashed"):
        raise RuntimeError("DRIVE_PARENT_MISMATCH")
    item = find(auth, PARENT, FOLDER)
    if item is None and create:
        item = checked(request("POST", API, headers=auth, params={"fields": FIELDS},
                               json=dict(name=FOLDER, parents=[PARENT],
                                         mimeType="application/vnd.google-apps.folder")), (200, 201))
    if not item:
        raise RuntimeError("TRACK_B_FOLDER_MISSING")
    item = metadata(auth, item["id"])
    if item["name"] != FOLDER or item["parents"] != [PARENT] or (
            item["mimeType"] != "application/vnd.google-apps.folder") or (
            not item["capabilities"]["canAddChildren"]):
        raise RuntimeError("TRACK_B_FOLDER_VERIFICATION_FAILED")
    return item


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def upload(auth, folder, path):
    size = path.stat().st_size
    md5 = digest(path, "md5")
    mime = {".zip": "application/zip", ".md": "text/markdown",
            ".ipynb": "application/x-ipynb+json"}[path.suffix]
    existing = find(auth, folder, path.name)
    if existing:
        if existing.get("md5Checksum") != md5:
            raise RuntimeError("DRIVE_RELEASE_NAME_COLLISION")
        identity = existing["id"]
    else:
        response = request("POST", "https://www.googleapis.com/upload/drive/v3/files",
                           params={"uploadType": "resumable", "fields": FIELDS},
                           headers={**auth, "X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(size)},
                           json=dict(name=path.name, parents=[folder], mimeType=mime))
        if response.status_code != 200 or "Location" not in response.headers:
            raise RuntimeError(f"DRIVE_UPLOAD_INIT_HTTP_{response.status_code}")
        session = response.headers["Location"]
        position = 0
        identity = None
        with path.open("rb") as stream:
            while position < size:
                stream.seek(position)
                block = stream.read(4*1024*1024)
                for attempt in range(4):
                    try:
                        response = request("PUT", session, data=block, timeout=180,
                                           headers={"Content-Type": mime,
                                                    "Content-Range": f"bytes {position}-{position+len(block)-1}/{size}"})
                        if response.status_code not in (429, 500, 502, 503, 504):
                            break
                    except RuntimeError:
                        if attempt == 3:
                            raise
                    time.sleep(2**attempt)
                if response.status_code in (200, 201):
                    identity = response.json()["id"]
                    break
                if response.status_code != 308 or not response.headers.get("Range", "").startswith("bytes=0-"):
                    raise RuntimeError(f"DRIVE_UPLOAD_HTTP_{response.status_code}")
                new_position = int(response.headers["Range"].split("-")[-1])+1
                if new_position <= position:
                    raise RuntimeError("DRIVE_UPLOAD_STALLED")
                position = new_position
        if not identity:
            raise RuntimeError("DRIVE_UPLOAD_INCOMPLETE")
    info = metadata(auth, identity)
    if (info["name"], int(info["size"]), info["parents"], info["md5Checksum"], info["trashed"]) != (
            path.name, size, [folder], md5, False):
        raise RuntimeError("DRIVE_READBACK_MISMATCH")
    return dict(info, sha256=digest(path, "sha256"), verified=True)

