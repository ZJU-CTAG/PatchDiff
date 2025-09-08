from datasets import load_from_disk
from src.config import SWEBENCH_VERIFIED
from src.instance_logger import InstanceLogger


def load_swebench(split):
    if split == "verified":
        return load_from_disk(SWEBENCH_VERIFIED)
    else:
        InstanceLogger().get_logger().error(
            f"Unsupported split of swebench: {split}, should be one of [verified]. ")
        return []


def load_swebench_dict(split: str = "verified"):
    ds = load_swebench(split)
    if not ds:
        return ds
    ret = dict()
    for instance in ds:
        instance_id = instance["instance_id"]
        ret[instance_id] = dict(instance)
    return ret
