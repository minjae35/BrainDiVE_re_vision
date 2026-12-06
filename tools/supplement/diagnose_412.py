"""Inspect the pinned first object without starting the downloader or opening staging."""
import argparse
import xml.etree.ElementTree as ET
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import download


def probe(label, req, listing_key=None):
    print(f"\n{label}: {req.get_method()} {req.full_url}", flush=True)
    for field, value in req.header_items():
        print(f"  > {field}: {value}")
    try:
        response = urlopen(req, timeout=15)
    except HTTPError as exc:
        response = exc
    except (OSError, URLError) as exc:
        print(f"  Transport error: {exc}")
        return
    with response:
        print(f"  HTTP {response.status}  {response.geturl()}")
        for field in ("ETag", "Content-Length", "Content-Range", "Last-Modified",
                      "Server", "Via", "Age", "X-Cache", "X-Amz-Request-Id", "X-Amz-Version-Id"):
            if response.headers.get(field) is not None:
                print(f"  < {field}: {response.headers[field]}")
        if listing_key and response.status == 200:
            ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
            doc = ET.fromstring(response.read(65537))
            matches = [obj for obj in doc.findall(ns + "Contents")
                       if obj.findtext(ns + "Key") == listing_key]
            if not matches:
                print("  No exact key in list response")
            for obj in matches:
                print("  Exact key:", {k: obj.findtext(ns + k) for k in
                                       ("Key", "ETag", "Size", "LastModified")})
        elif isinstance(response, HTTPError) and req.get_method() == "GET":
            try:
                doc = ET.fromstring(response.read(8192))
            except ET.ParseError:
                print("  Error response has no parseable S3 XML")
            else:
                print("  Error fields:", {k: doc.findtext(k) for k in
                                          ("Code", "Condition", "RequestId") if doc.findtext(k)})
        # A successful object GET is bounded to one requested byte. Do not read or save it.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--get-one-byte", action="store_true",
                        help="also send a conditional GET for bytes=0-0 and close after headers")
    args = parser.parse_args()
    row = download.load_plan()[0]
    key = download.shared_key(row)
    url = download.url(row)
    tag = '"' + row["etag"] + '"'
    full_range = "bytes=0-{}".format(min(download.CHUNK, int(row["bytes"])) - 1)
    headers = {"Accept-Encoding": "identity", "If-Match": tag}
    print("Pinned:", row["s3_uri"], row["bytes"], "bytes,", tag, row["last_modified"])
    query = urlencode({"list-type": "2", "prefix": key, "max-keys": "1"})
    probe("Live inventory", Request(download.ENDPOINT + "?" + query), listing_key=key)
    probe("Current object", Request(url, method="HEAD", headers={"Accept-Encoding": "identity"}))
    probe("Pinned condition", Request(url, method="HEAD", headers=headers))
    probe("Pinned condition and original range",
          Request(url, method="HEAD", headers={**headers, "Range": full_range}))
    if args.get_one_byte:
        probe("Conditional GET probe", Request(url, headers={**headers, "Range": "bytes=0-0"}))


if __name__ == "__main__":
    main()
