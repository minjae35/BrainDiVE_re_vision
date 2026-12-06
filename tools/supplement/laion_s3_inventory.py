"""List public S3 metadata for the BrainDiVE audit. Never requests object bodies."""

import csv
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen


ENDPOINT = "https://laion-fmri.s3.us-west-2.amazonaws.com/"
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
FIELDS = ("Key", "Size", "ETag", "LastModified")
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_prefix(prefix):
    query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    while True:
        for attempt in range(3):
            try:
                with urlopen(ENDPOINT + "?" + urlencode(query), timeout=60) as response:
                    page = ET.parse(response).getroot()
                break
            except URLError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if page.tag != "{" + NS["s"] + "}ListBucketResult":
            raise ValueError("Unexpected response for " + prefix)
        for item in page.findall("s:Contents", NS):
            yield [item.find("s:" + field, NS).text for field in FIELDS]
        if page.findtext("s:IsTruncated", namespaces=NS) == "false":
            return
        token = page.findtext("s:NextContinuationToken", namespaces=NS)
        if not token or token == query.get("continuation-token"):
            raise ValueError("Invalid pagination token for " + prefix)
        query["continuation-token"] = token


def main():
    prefixes = ["stimuli/", "archive/embeddings/v1/"]
    for tree in ("rois", "localizers", "retinotopy", "glmsingle-tedana"):
        prefixes.extend("derivatives/{}/{}/".format(tree, s) for s in SUBJECTS)
    directory = Path(__file__).resolve().parent
    with tempfile.NamedTemporaryFile(mode="w", suffix=".partial", dir=str(directory),
                                     prefix="laion_s3_objects_", delete=False,
                                     newline="", encoding="utf-8") as output:
        partial = Path(output.name)
        try:
            writer = csv.writer(output, delimiter="\t")
            writer.writerow(FIELDS)
            for prefix in prefixes:
                writer.writerows(list_prefix(prefix))
            output.flush()
            os.fsync(output.fileno())
            final = partial.with_suffix(".tsv")
            os.link(str(partial), str(final))
        finally:
            partial.unlink()
    print(final)


if __name__ == "__main__":
    main()
