"""2026-11-01: XML cache identity independent of ElementTree's prefix registry."""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace

COLLADA_NAMESPACE = "http://www.collada.org/2005/11/COLLADASchema"


def _serialized_digest(root):
    # 2026-12-01: ElementTree streams the same US-ASCII XML as tostring.
    # Avoid allocating another full vehicle document in each worker.
    digest = hashlib.sha256()

    def write(data):
        digest.update(data)
        return len(data)

    ET.ElementTree(root).write(SimpleNamespace(write=write), encoding="us-ascii")
    return digest.hexdigest()


def xml_cache_digest(root: ET.Element) -> str:
    """2026-11-01: Retain standard app keys without reading/writing global prefixes.

    Normal COLLADA uses one element namespace and unqualified attributes. A
    private copy with literal names reproduces the app's former default-namespace
    serialization exactly. Other XML uses expanded names and explicit child
    counts, so namespace changes and tree edits cannot disappear from the key.
    """
    nodes = list(root.iter())
    plain_attributes = all(
        isinstance(key, str) and key != "xmlns" and "{" not in key and ":" not in key
        and isinstance(value, str)
        for node in nodes for key, value in node.items()
    )
    plain_text = all(
        (node.text is None or isinstance(node.text, str))
        and (node.tail is None or isinstance(node.tail, str)) for node in nodes
    )
    prefix = "{" + COLLADA_NAMESPACE + "}"
    if plain_attributes and plain_text:
        if all(isinstance(node.tag, str) and node.tag.startswith(prefix) for node in nodes):
            # 2026-11-01: Text/attributes remain byte-for-byte significant;
            # no rounding, whitespace stripping or mutation of the source tree.
            document = copy.deepcopy(root)
            for node in document.iter():
                node.tag = node.tag[len(prefix):]
            document.attrib = {"xmlns": COLLADA_NAMESPACE, **document.attrib}
            return _serialized_digest(document)
        if all(isinstance(node.tag, str) and "{" not in node.tag and ":" not in node.tag
               for node in nodes):
            return _serialized_digest(root)

    def name(value):
        if isinstance(value, ET.QName):
            return value.text
        if value is ET.Comment:
            return ["comment"]
        if value is ET.ProcessingInstruction:
            return ["processing-instruction"]
        if value is None or isinstance(value, str):
            return value
        raise TypeError(f"Unsupported XML cache value: {type(value).__name__}")

    def content(value):
        return ["qname", value.text] if isinstance(value, ET.QName) else name(value)

    # 2026-11-01: Mixed/unqualified elements, qualified attributes, QName values
    # and comments need an expanded-name representation to avoid conflating
    # distinct namespaces. Preorder plus child counts preserves the hierarchy.
    records = [(name(node.tag), [(name(key), content(value)) for key, value in node.items()],
                content(node.text), content(node.tail), len(node)) for node in nodes]
    payload = json.dumps(["expanded-xml-v1", records], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
