#!/usr/bin/env python3
"""A minimal S3-compatible server for the tests of the checkpoint backup. localhost ONLY.

It VERIFIES what the client sends the way a real store does: the SigV4 signature (so a client that signs wrongly is rejected with 403), x-amz-content-sha256 against the
body, Content-MD5 against the body, multipart part ETags at COMPLETE. It speaks path-style and virtual-hosted addressing.

Supported: PUT/GET(Range)/HEAD/DELETE object, ListObjectsV2 (prefix, delimiter, continuation-token, max-keys), multipart (create, upload part, complete, abort, list uploads,
list parts), and failure injection through POST /__fault  [{"match": {"method":"PUT","contains":"partNumber=2"}, "action":"drop_mid_body", "times":1, "skip":0}]:
  drop_mid_body    read half of the request body, then close the connection without answering (a dropped connection mid-part)
  status_500       answer 500 InternalError without storing anything
  status_503       answer 503 SlowDown
  truncate_get     answer a GET with the full Content-Length but only half of the body, then close
  corrupt_put      flip one bit of the body AFTER the client computed its checksums (in-flight corruption; the server's digest check must reject it)
  wrong_etag       store the object but answer with a wrong ETag
  store_corrupt    store a body with one flipped bit and answer success (bit rot at rest; only an end-to-end SHA-256 can find it)
  delay            sleep one second before handling the request (slow store)
  complete_200_error  answer COMPLETE with HTTP 200 and an <Error> body (a documented S3 behaviour)
  redirect         answer with 307 and a Location pointing at this server's /__redirected (a client that follows it would re-send its signed request there; the log shows it)
  big_body         answer a GET with 200 and a 16 MiB body of zeros (a hostile store: the client must bound what it keeps in memory / on disk)
  slow_body        answer a GET with a 1000-byte Content-Length and dribble one byte every 0.4 s (a slow-loris store: only a total deadline stops it)
POST /__age_uploads?seconds=N makes every unfinished multipart upload N seconds older; ListMultipartUploads pages at --max-uploads (default 1000) with key / upload-id markers.
GET /__stats returns the request log, GET /__objects the keys with their size and sha256.

POST /__listing <xml> makes every ListObjectsV2 answer that canned document (a lying store: hostile prefixes / keys); POST /__listing with an empty body clears it.
--tls-cert F --tls-key F serve HTTPS (tests of certificate verification with a locally generated CA).

usage: fake_s3.py --access-key K --secret-key S [--region R] [--bucket B] [--port P] [--max-keys N] [--tls-cert F --tls-key F]   (prints "PORT <n>" when ready)
"""
import argparse
import hashlib
import hmac
import json
import re
import socketserver
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"objects": {}, "uploads": {}, "faults": [], "log": [], "lock": threading.Lock(), "seq": 0, "listing": None}
ARGS = None


def md5hex(b):
    return hashlib.md5(b).hexdigest()


def sign_key(secret, date, region, service):
    k = hmac.new(("AWS4" + secret).encode(), date.encode(), hashlib.sha256).digest()
    for p in (region, service, "aws4_request"):
        k = hmac.new(k, p.encode(), hashlib.sha256).digest()
    return k


def xml_escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-s3/1"

    def log_message(self, *a):
        pass

    # ---- plumbing ----
    def reply(self, status, body=b"", headers=None, ctype="application/xml"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)) if self.command != "HEAD" or not (headers or {}).get("Content-Length") else headers["Content-Length"])
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            if k != "Content-Length":
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self._status = status

    def error(self, status, code, msg):
        self.reply(status, "<?xml version='1.0'?><Error><Code>%s</Code><Message>%s</Message></Error>" % (code, xml_escape(msg)))

    def take_fault(self, kinds):
        with STATE["lock"]:
            for f in STATE["faults"]:
                m = f["match"]
                if f["action"] not in kinds:
                    continue
                if m.get("method") and m["method"] != self.command:
                    continue
                if m.get("contains") and m["contains"] not in self.path:
                    continue
                if f.get("skip", 0) > 0:
                    f["skip"] -= 1
                    continue
                if f.get("times", 1) <= 0:
                    continue
                f["times"] = f.get("times", 1) - 1
                return f["action"]
        return None

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ---- auth ----
    def verify_sig(self, body):
        auth = self.headers.get("Authorization", "")
        m = re.match(r"AWS4-HMAC-SHA256 Credential=([^/]+)/(\d{8})/([^/]+)/s3/aws4_request, SignedHeaders=([^,]+), Signature=([0-9a-f]+)$", auth)
        if not m:
            return "AccessDenied", "missing or malformed Authorization"
        ak, date, region, signed, sig = m.groups()
        if ak != ARGS.access_key:
            return "InvalidAccessKeyId", "unknown access key"
        if region != ARGS.region:
            return "AuthorizationHeaderMalformed", "wrong region %s" % region
        amz_date = self.headers.get("x-amz-date", "")
        if not amz_date.startswith(date):
            return "AccessDenied", "date mismatch"
        parsed = urllib.parse.urlsplit(self.path)
        q = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        enc = lambda s: urllib.parse.quote(s, safe="-_.~")
        cq = "&".join("%s=%s" % kv for kv in sorted((enc(k), enc(v)) for k, v in q))
        hdrs = []
        for name in signed.split(";"):
            # a real store (S3-compatible object storage, AWS) folds repeated headers into "a, a" before it builds the canonical request: a client that sends Content-Type twice
            # signs one value and is rejected with SignatureDoesNotMatch (found against S3-compatible storage, 2026-12-05)
            vs = self.headers.get_all(name)
            v = ", ".join(vs) if vs else None
            if v is None:
                return "SignatureDoesNotMatch", "signed header %s missing" % name
            hdrs.append("%s:%s\n" % (name, " ".join(v.split())))
        payload = self.headers.get("x-amz-content-sha256", "")
        canon = "\n".join([self.command, parsed.path, cq, "".join(hdrs), signed, payload])
        sts = "\n".join(["AWS4-HMAC-SHA256", amz_date, "%s/%s/s3/aws4_request" % (date, region), hashlib.sha256(canon.encode()).hexdigest()])
        want = hmac.new(sign_key(ARGS.secret_key, date, region, "s3"), sts.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(want, sig):
            return "SignatureDoesNotMatch", "the request signature does not match"
        if payload not in ("UNSIGNED-PAYLOAD",) and payload != hashlib.sha256(body).hexdigest():
            return "XAmzContentSHA256Mismatch", "x-amz-content-sha256 does not match the body"
        return None

    def split_target(self):
        parsed = urllib.parse.urlsplit(self.path)
        host = (self.headers.get("Host") or "").split(":")[0]
        path = urllib.parse.unquote(parsed.path)
        q = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
        if host.startswith(ARGS.bucket + "."):
            return ARGS.bucket, path.lstrip("/"), q
        parts = path.lstrip("/").split("/", 1)
        return parts[0], (parts[1] if len(parts) > 1 else ""), q

    # ---- dispatch ----
    def handle_any(self):
        self._status = 0
        try:
            self.dispatch()
        finally:
            with STATE["lock"]:
                STATE["log"].append({"method": self.command, "path": urllib.parse.urlsplit(self.path).path, "query": urllib.parse.urlsplit(self.path).query, "status": getattr(self, "_status", 0)})

    do_GET = do_PUT = do_POST = do_DELETE = do_HEAD = handle_any

    def dispatch(self):
        if self.path.startswith("/__"):
            return self.admin()
        if self.take_fault({"delay"}):
            import time
            time.sleep(1.0)
        fault = self.take_fault({"drop_mid_body", "status_500", "status_503"})
        if fault == "drop_mid_body":
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n // 2)
            self.close_connection = True
            self.connection.close()
            self._status = -1
            return
        body = self.read_body()
        if self.take_fault({"redirect"}):
            self.send_response(307)
            self.send_header("Location", "%s://127.0.0.1:%d/__redirected" % ("https" if ARGS.tls_cert else "http", self.server.server_address[1]))
            self.send_header("Content-Length", "0")
            self.end_headers()
            self._status = 307
            return
        if self.command == "GET" and self.take_fault({"big_body"}):
            n = 16 * 1024 * 1024
            self.send_response(200)
            self.send_header("Content-Length", str(n))
            self.end_headers()
            try:
                chunk = b"\0" * 65536
                for _ in range(n // len(chunk)):
                    self.wfile.write(chunk)
            except (ConnectionError, BrokenPipeError):
                pass
            self.close_connection = True
            self._status = -3
            return
        if self.command == "GET" and self.take_fault({"slow_body"}):
            import time
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            try:
                for _ in range(1000):
                    self.wfile.write(b"x"); self.wfile.flush(); time.sleep(0.4)
            except (ConnectionError, BrokenPipeError):
                pass
            self.close_connection = True
            self._status = -4
            return
        if fault == "status_500":
            return self.error(500, "InternalError", "injected")
        if fault == "status_503":
            return self.error(503, "SlowDown", "injected")
        if body and self.take_fault({"corrupt_put"}):
            b = bytearray(body); b[len(b) // 2] ^= 0x01; body = bytes(b)
        err = self.verify_sig(body)
        if err:
            return self.error(403, err[0], err[1])
        cmd5 = self.headers.get("Content-MD5")
        if cmd5 is not None:
            import base64
            if base64.b64encode(hashlib.md5(body).digest()).decode() != cmd5:
                return self.error(400, "BadDigest", "The Content-MD5 you specified did not match what we received.")
        bucket, key, q = self.split_target()
        if bucket != ARGS.bucket:
            return self.error(404, "NoSuchBucket", bucket)
        m = self.command
        if key == "":
            if m == "GET" and "uploads" in q:
                return self.list_uploads(q)
            if m == "GET":
                return self.list_objects(q)
            return self.error(405, "MethodNotAllowed", "bucket")
        if m == "POST" and "uploads" in q:
            return self.create_upload(key)
        if m == "PUT" and "partNumber" in q:
            return self.put_part(key, q, body)
        if m == "POST" and "uploadId" in q:
            return self.complete(key, q, body)
        if m == "DELETE" and "uploadId" in q:
            with STATE["lock"]:
                STATE["uploads"].pop(q["uploadId"], None)
            return self.reply(204)
        if m == "GET" and "uploadId" in q:
            return self.list_parts(key, q)
        if m == "PUT":
            return self.put_object(key, body)
        if m in ("GET", "HEAD"):
            return self.get_object(key, m)
        if m == "DELETE":
            with STATE["lock"]:
                STATE["objects"].pop(key, None)
            return self.reply(204)
        self.error(405, "MethodNotAllowed", m)

    # ---- objects ----
    def put_object(self, key, body):
        stored = body
        if body and self.take_fault({"store_corrupt"}):
            b = bytearray(body); b[len(b) // 2] ^= 0x01; stored = bytes(b)
        etag = md5hex(body)
        meta = {k.lower()[len("x-amz-meta-"):]: v for k, v in self.headers.items() if k.lower().startswith("x-amz-meta-")}
        with STATE["lock"]:
            STATE["objects"][key] = {"data": stored, "etag": etag, "meta": meta}
        if self.take_fault({"wrong_etag"}):
            etag = "0" * 32
        self.reply(200, b"", {"ETag": '"%s"' % etag})

    def get_object(self, key, method):
        with STATE["lock"]:
            o = STATE["objects"].get(key)
        if not o:
            return self.error(404, "NoSuchKey", key)
        data = o["data"]
        hdr = {"ETag": '"%s"' % o["etag"], "Accept-Ranges": "bytes"}
        for k, v in o["meta"].items():
            hdr["x-amz-meta-" + k] = v
        rng = self.headers.get("Range")
        status = 200
        if rng:
            mm = re.match(r"bytes=(\d+)-(\d*)$", rng)
            if mm:
                a = int(mm.group(1)); b = int(mm.group(2)) if mm.group(2) else len(data) - 1
                if a >= len(data):
                    return self.error(416, "InvalidRange", "range")
                hdr["Content-Range"] = "bytes %d-%d/%d" % (a, min(b, len(data) - 1), len(data))
                data = data[a:b + 1]; status = 206
        if method == "HEAD":
            hdr["Content-Length"] = str(len(o["data"]))
            return self.reply(200, b"", hdr)
        if self.take_fault({"truncate_get"}):
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            for k, v in hdr.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data[: len(data) // 2])
            self.wfile.flush()
            self.close_connection = True
            self.connection.close()
            self._status = -2
            return
        self.reply(status, data, hdr, ctype="application/octet-stream")

    def list_objects(self, q):
        with STATE["lock"]:
            canned = STATE["listing"]
        if canned is not None:
            return self.reply(200, canned)
        prefix = q.get("prefix", ""); delim = q.get("delimiter", ""); tok = q.get("continuation-token", "")
        maxk = int(q["max-keys"]) if q.get("max-keys") else ARGS.max_keys
        with STATE["lock"]:
            keys = sorted(k for k in STATE["objects"] if k.startswith(prefix))
            items = []
            seen = set()
            for k in keys:
                if delim and delim in k[len(prefix):]:
                    cp = prefix + k[len(prefix):].split(delim)[0] + delim
                    if cp not in seen:
                        seen.add(cp); items.append(("P", cp))
                else:
                    items.append(("K", k))
            objs = dict(STATE["objects"])
        start = 0
        if tok:
            start = int(tok)
        page = items[start:start + maxk]
        trunc = start + maxk < len(items)
        x = "<?xml version='1.0'?><ListBucketResult><Name>%s</Name><Prefix>%s</Prefix><IsTruncated>%s</IsTruncated>" % (ARGS.bucket, xml_escape(prefix), "true" if trunc else "false")
        if trunc:
            x += "<NextContinuationToken>%d</NextContinuationToken>" % (start + maxk)
        for kind, k in page:
            if kind == "K":
                o = objs[k]
                x += "<Contents><Key>%s</Key><Size>%d</Size><ETag>\"%s\"</ETag></Contents>" % (xml_escape(k), len(o["data"]), o["etag"])
            else:
                x += "<CommonPrefixes><Prefix>%s</Prefix></CommonPrefixes>" % xml_escape(k)
        self.reply(200, x + "</ListBucketResult>")

    # ---- multipart ----
    def create_upload(self, key):
        with STATE["lock"]:
            STATE["seq"] += 1
            uid = "up%06d" % STATE["seq"]
            STATE["uploads"][uid] = {"key": key, "initiated": time.time(), "parts": {}, "meta": {k.lower()[len("x-amz-meta-"):]: v for k, v in self.headers.items() if k.lower().startswith("x-amz-meta-")}}
        self.reply(200, "<?xml version='1.0'?><InitiateMultipartUploadResult><Bucket>%s</Bucket><Key>%s</Key><UploadId>%s</UploadId></InitiateMultipartUploadResult>" % (ARGS.bucket, xml_escape(key), uid))

    def put_part(self, key, q, body):
        uid = q["uploadId"]
        stored = body
        if body and self.take_fault({"store_corrupt"}):
            b = bytearray(body); b[len(b) // 2] ^= 0x01; stored = bytes(b)
        with STATE["lock"]:
            up = STATE["uploads"].get(uid)
            if not up or up["key"] != key:
                return self.error(404, "NoSuchUpload", uid)
            up["parts"][int(q["partNumber"])] = {"data": stored, "etag": md5hex(body)}
        etag = md5hex(body)
        if self.take_fault({"wrong_etag"}):
            etag = "f" * 32
        self.reply(200, b"", {"ETag": '"%s"' % etag})

    def list_parts(self, key, q):
        with STATE["lock"]:
            up = STATE["uploads"].get(q["uploadId"])
            if not up:
                return self.error(404, "NoSuchUpload", q["uploadId"])
            parts = sorted(up["parts"].items())
        marker = int(q.get("part-number-marker") or 0)
        parts = [p for p in parts if p[0] > marker]
        page = parts[: ARGS.max_keys]
        trunc = len(parts) > len(page)
        x = "<?xml version='1.0'?><ListPartsResult><IsTruncated>%s</IsTruncated>" % ("true" if trunc else "false")
        if trunc:
            x += "<NextPartNumberMarker>%d</NextPartNumberMarker>" % page[-1][0]
        for n, p in page:
            x += "<Part><PartNumber>%d</PartNumber><ETag>\"%s\"</ETag><Size>%d</Size></Part>" % (n, p["etag"], len(p["data"]))
        self.reply(200, x + "</ListPartsResult>")

    def list_uploads(self, q):
        prefix = q.get("prefix", "")
        key_marker, id_marker = q.get("key-marker", ""), q.get("upload-id-marker", "")
        maxu = int(q["max-uploads"]) if q.get("max-uploads") else ARGS.max_uploads
        with STATE["lock"]:
            ups = sorted(((d["key"], u, d.get("initiated", 0)) for u, d in STATE["uploads"].items() if d["key"].startswith(prefix)))
        # S3 order: by key, then upload id; the markers name the last item of the previous page
        if key_marker or id_marker:
            ups = [t for t in ups if (t[0], t[1]) > (key_marker, id_marker)]
        page, trunc = ups[:maxu], len(ups) > maxu
        x = "<?xml version='1.0'?><ListMultipartUploadsResult><IsTruncated>%s</IsTruncated>" % ("true" if trunc else "false")
        if trunc and page:
            x += "<NextKeyMarker>%s</NextKeyMarker><NextUploadIdMarker>%s</NextUploadIdMarker>" % (xml_escape(page[-1][0]), page[-1][1])
        for k, u, t in page:
            ini = "" if t is None else "<Initiated>%s</Initiated>" % time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t))
            x += "<Upload><Key>%s</Key><UploadId>%s</UploadId>%s</Upload>" % (xml_escape(k), u, ini)
        self.reply(200, x + "</ListMultipartUploadsResult>")

    def complete(self, key, q, body):
        uid = q["uploadId"]
        with STATE["lock"]:
            up = STATE["uploads"].get(uid)
        if not up or up["key"] != key:
            return self.error(404, "NoSuchUpload", uid)
        want = re.findall(r"<PartNumber>(\d+)</PartNumber>\s*<ETag>\"?([0-9a-f]+)\"?</ETag>", body.decode())
        if not want:
            return self.error(400, "MalformedXML", "no parts")
        data = b""; digests = b""
        for i, (n, etag) in enumerate(want):
            p = up["parts"].get(int(n))
            if not p:
                return self.error(400, "InvalidPart", "part %s missing" % n)
            if p["etag"] != etag:
                return self.error(400, "InvalidPart", "part %s etag mismatch" % n)
            if i < len(want) - 1 and len(p["data"]) < 5 * 1024 * 1024 and not ARGS.allow_small_parts:
                return self.error(400, "EntityTooSmall", "part %s is below the 5 MiB minimum" % n)
            data += p["data"]; digests += bytes.fromhex(p["etag"])
        etag = "%s-%d" % (md5hex(digests), len(want))
        with STATE["lock"]:
            STATE["objects"][key] = {"data": data, "etag": etag, "meta": up["meta"]}
            STATE["uploads"].pop(uid, None)
        if self.take_fault({"complete_200_error"}):
            return self.reply(200, "<?xml version='1.0'?><Error><Code>InternalError</Code><Message>injected after 200</Message></Error>")
        if self.take_fault({"wrong_etag"}):
            etag = "0" * 32 + "-%d" % len(want)
        self.reply(200, "<?xml version='1.0'?><CompleteMultipartUploadResult><Bucket>%s</Bucket><Key>%s</Key><ETag>\"%s\"</ETag></CompleteMultipartUploadResult>" % (ARGS.bucket, xml_escape(key), etag))

    # ---- admin (test control, unsigned, localhost) ----
    def admin(self):
        if self.path.startswith("/__fault"):
            body = self.read_body()
            with STATE["lock"]:
                STATE["faults"] = json.loads(body or b"[]")
            return self.reply(200, b"{}", ctype="application/json")
        if self.path.startswith("/__stats"):
            with STATE["lock"]:
                return self.reply(200, json.dumps(STATE["log"]), ctype="application/json")
        if self.path.startswith("/__objects"):
            with STATE["lock"]:
                d = {k: {"size": len(o["data"]), "sha256": hashlib.sha256(o["data"]).hexdigest(), "etag": o["etag"]} for k, o in STATE["objects"].items()}
                d["__uploads"] = {u: {"key": v["key"], "parts": sorted(v["parts"])} for u, v in STATE["uploads"].items()}
            return self.reply(200, json.dumps(d), ctype="application/json")
        if self.path.startswith("/__age_uploads"):   # ?seconds=N : every unfinished upload so far was started N seconds earlier (tests of the age filter)
            secs = float(self.path.split("seconds=", 1)[1]) if "seconds=" in self.path else 0.0
            with STATE["lock"]:
                for d in STATE["uploads"].values():
                    d["initiated"] = (d.get("initiated") or time.time()) - secs
            return self.reply(200, b"{}", ctype="application/json")
        if self.path.startswith("/__strip_initiated"):   # the listing omits the Initiated element of every unfinished upload (a store that does not say how old they are)
            with STATE["lock"]:
                for d in STATE["uploads"].values():
                    d["initiated"] = None
            return self.reply(200, b"{}", ctype="application/json")
        if self.path.startswith("/__listing"):
            body = self.read_body()
            with STATE["lock"]:
                STATE["listing"] = body.decode() if body else None
            return self.reply(200, b"{}", ctype="application/json")
        if self.path.startswith("/__put"):   # seed an object directly
            body = self.read_body()
            if "?key=" not in self.path:
                return self.error(400, "InvalidRequest", "missing key=")
            key = urllib.parse.unquote(self.path.split("?key=", 1)[1])
            with STATE["lock"]:
                STATE["objects"][key] = {"data": body, "etag": md5hex(body), "meta": {}}
            return self.reply(200, b"{}", ctype="application/json")
        self.reply(404)


class S(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request, client_address):
        import traceback
        e = sys.exc_info()[1]
        if not isinstance(e, (ConnectionError, BrokenPipeError)):   # a client that hung up mid-request is the point of the fault tests; anything else is a bug here
            traceback.print_exc()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--access-key", required=True)
    ap.add_argument("--secret-key", required=True)
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--bucket", default="ckpt-bucket")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--max-keys", type=int, default=1000)
    ap.add_argument("--max-uploads", type=int, default=1000)
    ap.add_argument("--allow-small-parts", action="store_true")
    ap.add_argument("--tls-cert")
    ap.add_argument("--tls-key")
    ARGS = ap.parse_args()
    srv = S(("127.0.0.1", ARGS.port), H)
    if ARGS.tls_cert:
        import ssl
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(ARGS.tls_cert, ARGS.tls_key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    parent = __import__("os").getppid()

    def watchdog():   # a test that is killed must not leave its server behind
        import os, time
        while True:
            time.sleep(1)
            if os.getppid() != parent:
                os._exit(0)
    threading.Thread(target=watchdog, daemon=True).start()
    print("PORT %d" % srv.server_address[1], flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
