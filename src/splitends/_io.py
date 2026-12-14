"""Local / S3 file helpers. boto3 is imported only when an s3:// path is used."""
import os
import tempfile

_S3 = None


def s3():
    global _S3
    if _S3 is None:
        import boto3

        _S3 = boto3.Session().client("s3")
    return _S3


def is_s3(p):
    return str(p).startswith("s3://")


def s3_split(p):
    b, _, k = str(p)[5:].partition("/")
    return b, k


def list_files(root):
    """All file paths under a local folder or an s3://bucket/prefix (recursive)."""
    root = str(root).rstrip("/")
    if is_s3(root):
        b, pre = s3_split(root)
        pre = pre + "/" if pre else ""
        pag = s3().get_paginator("list_objects_v2")
        return {f"s3://{b}/{o['Key']}" for pg in pag.paginate(Bucket=b, Prefix=pre) for o in pg.get("Contents", [])}
    return {os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs}


def read_text(p):
    if is_s3(p):
        b, k = s3_split(p)
        return s3().get_object(Bucket=b, Key=k)["Body"].read().decode()
    with open(p) as f:
        return f.read()


def local_copy(p, dirname=None):
    """Return a local path for p, downloading it first if it is on S3."""
    if not is_s3(p):
        return str(p)
    dst = os.path.join(dirname or tempfile.mkdtemp(), os.path.basename(str(p)))
    s3().download_file(*s3_split(p), dst)
    return dst
