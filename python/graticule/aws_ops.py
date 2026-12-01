"""EC2 provisioning, instance identity and S3 result upload for the cloud profile."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import ProxyHandler, Request, build_opener

from .common import digest, put_json


def instance_identity():
    # IMDSv2 on the running EC2 host. The token stays process-local.
    endpoint = "http://169.254.169.254/latest"
    http = build_opener(ProxyHandler({}))
    request = Request(endpoint + "/api/token", method="PUT",
                      headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
    with http.open(request, timeout=3) as reply:
        token = reply.read().decode("ascii")
    request = Request(endpoint + "/dynamic/instance-identity/document",
                      headers={"X-aws-ec2-metadata-token": token})
    with http.open(request, timeout=3) as reply:
        identity = json.load(reply)
    fields = ("instanceId", "instanceType", "architecture", "imageId", "region", "availabilityZone")
    return {key: identity[key] for key in fields}

def provision(config, role, execute, log):

    settings = config["instances"][role]
    plan = dict(region=config["region"], role=role, settings=settings, on_demand=True)
    if not execute:
        put_json(log, {"status": "plan", **plan})
        return
    import boto3
    if not config["on_demand"]:
        raise ValueError("Graticule timings require on-demand capacity")
    for key in ("subnet_id", "security_group", "instance_profile", "kernel"):
        if not config.get(key):
            raise ValueError(f"fill AWS config field {key}")
    if not settings["ami"]:
        raise ValueError(f"pin an AMI for {role}")
    api = boto3.client("ec2",region_name=config["region"])
    subnet=api.describe_subnets(SubnetIds=[config["subnet_id"]])["Subnets"][0]
    offers = api.describe_instance_type_offerings(LocationType="availability-zone", Filters=[
        {"Name":"instance-type","Values":[settings["type"]]},
        {"Name":"location","Values":[subnet["AvailabilityZone"]]},
    ])["InstanceTypeOfferings"]
    if not offers:
        raise RuntimeError(f"{settings['type']} unavailable in the subnet's availability zone")
    ami=api.describe_images(ImageIds=[settings["ami"]])["Images"][0]
    if ami["Architecture"]!=settings["architecture"]:
        raise ValueError("AMI does not match requested architecture")
    token=hashlib.sha256(json.dumps({"namespace":config["namespace"], **plan},sort_keys=True).encode()).hexdigest()
    response = api.run_instances(ImageId=settings["ami"],InstanceType=settings["type"],MinCount=1,MaxCount=1,
        ClientToken=token,SubnetId=config["subnet_id"],SecurityGroupIds=[config["security_group"]],
        IamInstanceProfile={"Name":config["instance_profile"]},
        MetadataOptions={"HttpTokens":"required","HttpEndpoint":"enabled"},
        BlockDeviceMappings=[{"DeviceName":ami["RootDeviceName"],"Ebs":{
           "VolumeType":"gp3","VolumeSize":config["root_volume_gib"],"Encrypted":True,"DeleteOnTermination":True}}],
        TagSpecifications=[{"ResourceType":"instance","Tags":[{"Key":"Name","Value":f"{config['namespace']}-{role}"},
            {"Key":"Project","Value":config["namespace"]}]}])
    launched=response["Instances"][0]
    put_json(log, {"status":"requested", "instance_id":launched["InstanceId"],"timestamp":time.time(),
                   "client_token":token,**plan})


def upload(config, root, prefix, execute, log):
    root=Path(root).resolve(strict=True)
    if not config.get("results_bucket") or not re.fullmatch(r"[\w./-]+", prefix) or ".." in prefix.split("/"):
        raise ValueError("set results_bucket in the AWS config and pass a relative --prefix")
    candidates=[]
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"symlink under results: {p}")
        if p.is_file() and p.suffix in {".json",".tsv",".log",".md",".tex"}:
            key=f"{prefix.rstrip('/')}/{p.relative_to(root).as_posix()}"
            candidates.append((p,key,digest(p)))
    if execute:
        import boto3
        api=boto3.client("s3",region_name=config["region"])
        for src,key,hash_ in candidates:
            api.upload_file(str(src),config["results_bucket"],key,
                            ExtraArgs={"ServerSideEncryption":"AES256","Metadata":{"sha256":hash_}})
    put_json(log, {"status":"uploaded" if execute else "plan",
                   "files":[{"key":key,"sha256":hash_} for _,key,hash_ in candidates]})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["provision","upload"])
    p.add_argument("--config",default="configs/aws.json")
    p.add_argument("--role",choices=["x86","arm","gpu"])
    p.add_argument("--root")
    p.add_argument("--prefix")
    p.add_argument("--log",required=True)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    if a.command=="provision":
        if not a.role:p.error("--role is required")
        provision(cfg,a.role,a.execute,a.log)
    else:
        if not a.root or not a.prefix:p.error("--root and --prefix are required")
        upload(cfg,a.root,a.prefix,a.execute,a.log)


if __name__=="__main__":
    main()
