#!/bin/bash
# Provisioning commands run in AWS CloudShell (region ap-southeast-2).
set -e
aws ec2 import-key-pair --key-name adaf-ec2 --public-key-material "fileb://$HOME/.ssh/adaf-ec2.pub"
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 create-security-group --group-name adaf-rec-sg --description 'ADAF-Rec: SSH, HTTP, HTTPS, PHP API' --vpc-id "$VPC" --query GroupId --output text)
for p in 22 80 443 8080; do aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port $p --cidr 0.0.0.0/0; done
AMI=$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text)
aws ec2 run-instances --image-id "$AMI" --instance-type t3.micro --key-name adaf-ec2 --security-group-ids "$SG" \
  --user-data file://deploy/ec2-user-data.sh \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=20,VolumeType=gp3}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=adaf-rec-devops}]'
