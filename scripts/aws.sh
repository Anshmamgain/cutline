#!/usr/bin/env bash
# One GPU box on AWS for training Laya. It shows the cost first and stops itself when idle.
#
#   scripts/aws.sh check          AWS CLI, login, GPU quota
#   scripts/aws.sh cost           what the box costs, before you start it
#   scripts/aws.sh up             start the box (asks first), then install Laya on it
#   scripts/aws.sh push           copy scripts, config and data to the box
#   scripts/aws.sh run "<cmd>"    run a command on the box, inside the repo, with Laya's Python
#   scripts/aws.sh pull           copy results/ back (add --weights to also copy runs/)
#   scripts/aws.sh ssh            open a shell on the box
#   scripts/aws.sh stop           stop the box; the disk stays and bills a little
#   scripts/aws.sh down           delete the box, its SSH key and its firewall rule
#
# Settings (environment variables):
#   LAYA_AWS_PROFILE   AWS CLI profile            (default: default)
#   LAYA_AWS_REGION    region                     (default: us-east-1)
#   LAYA_INSTANCE      instance type              (default: g5.xlarge, one 24 GB A10G GPU)
#   LAYA_MAX_HOURS     hard stop after this long  (default: 3)
#   LAYA_IDLE_MINUTES  stop after this long idle  (default: 30)
#   LAYA_DISK_GB       disk size                  (default: 100)
set -euo pipefail

PROFILE="${LAYA_AWS_PROFILE:-default}"
REGION="${LAYA_AWS_REGION:-us-east-1}"
ITYPE="${LAYA_INSTANCE:-g5.xlarge}"
MAX_HOURS="${LAYA_MAX_HOURS:-3}"
IDLE_MIN="${LAYA_IDLE_MINUTES:-30}"
DISK_GB="${LAYA_DISK_GB:-100}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE="$ROOT/.laya-box"
AMI_PARAM="/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
REMOTE_DIR="${LAYA_REMOTE_DIR:-cutline}"

aws_() { aws --profile "$PROFILE" --region "$REGION" "$@"; }
say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
load_state() { [ -f "$STATE" ] || die "no box yet. Run: scripts/aws.sh up"; source "$STATE"; }
ssh_opts() { echo "-i $KEY_FILE -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$HOME/.ssh/laya_known_hosts -o ConnectTimeout=10 -o ServerAliveInterval=30"; }
box_ip() { aws_ ec2 describe-instances --instance-ids "$INSTANCE_ID" --query "Reservations[0].Instances[0].PublicIpAddress" --output text; }

vcpus_of() { aws_ ec2 describe-instance-types --instance-types "$1" --query "InstanceTypes[0].VCpuInfo.DefaultVCpus" --output text; }

hourly_price() {
  # On-demand Linux price from the AWS Pricing API, or a fallback table if the call fails.
  local loc json
  loc=$(aws --profile "$PROFILE" ssm get-parameter --region us-east-1 \
        --name "/aws/service/global-infrastructure/regions/$REGION/longName" --query Parameter.Value --output text 2>/dev/null || true)
  json=$(aws --profile "$PROFILE" pricing get-products --region us-east-1 --service-code AmazonEC2 --filters \
    "Type=TERM_MATCH,Field=instanceType,Value=$ITYPE" "Type=TERM_MATCH,Field=location,Value=$loc" \
    "Type=TERM_MATCH,Field=operatingSystem,Value=Linux" "Type=TERM_MATCH,Field=tenancy,Value=Shared" \
    "Type=TERM_MATCH,Field=preInstalledSw,Value=NA" "Type=TERM_MATCH,Field=capacitystatus,Value=Used" \
    --output json 2>/dev/null || true)
  python3 - "$json" "$ITYPE" <<'PY'
import json, sys
raw, itype = sys.argv[1], sys.argv[2]
fallback = {"g4dn.xlarge": 0.526, "g5.xlarge": 1.006, "g6.xlarge": 0.805, "g5.2xlarge": 1.212}
try:
    item = json.loads(json.loads(raw)["PriceList"][0])
    term = next(iter(item["terms"]["OnDemand"].values()))
    print(next(iter(term["priceDimensions"].values()))["pricePerUnit"]["USD"])
except Exception:
    print(fallback.get(itype, 0))
PY
}

cmd_check() {
  command -v aws >/dev/null || die "install the AWS CLI first: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html"
  aws_ sts get-caller-identity --query Arn --output text >/dev/null 2>&1 \
    || die "AWS login failed for profile '$PROFILE'. Run: aws configure --profile $PROFILE  (or: aws sso login --profile $PROFILE)"
  say "AWS login: ok (profile $PROFILE, region $REGION)"
  local need have
  need=$(vcpus_of "$ITYPE")
  have=$(aws_ service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query Quota.Value --output text 2>/dev/null || echo "?")
  say "GPU quota (on-demand G instances): ${have} vCPUs. $ITYPE needs $need."
  if [ "$have" != "?" ] && python3 -c "import sys; sys.exit(0 if float('$have') >= $need else 1)"; then
    say "quota: ok"
  else
    say "quota: too low. Ask AWS for $need vCPUs (approval can take a day):"
    say "  aws --profile $PROFILE --region $REGION service-quotas request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value $need"
    return 1
  fi
}

cmd_cost() {
  local price
  price=$(hourly_price)
  python3 - "$price" "$ITYPE" "$REGION" "$MAX_HOURS" "$IDLE_MIN" "$DISK_GB" <<'PY'
import sys
price, itype, region, max_h, idle, disk = float(sys.argv[1]), *sys.argv[2:4], float(sys.argv[4]), sys.argv[5], float(sys.argv[6])
disk_month = disk * 0.08
print(f"{itype} in {region}: ${price:.3f} an hour while running (on-demand).")
print(f"  a typical session (setup, 5 to 8 training runs, evals): about 1 hour = about ${price:.2f}")
print(f"  the most it can cost before it stops itself: {max_h:g} h = ${price * max_h:.2f}")
print(f"  it also stops after {idle} idle minutes.")
print(f"  while stopped, the {disk:g} GB disk costs about ${disk_month:.2f} a month. 'down' deletes it.")
PY
}

user_data() {
  cat <<EOF
#!/bin/bash
# Hard stop, whatever happens.
shutdown -h +$((MAX_HOURS * 60)) "laya: max hours reached"
# Idle stop: no training, eval or SSH session for $IDLE_MIN minutes.
cat > /usr/local/bin/laya-idle <<'IDLE'
#!/bin/bash
STAMP=/var/tmp/laya-last-busy
[ -f \$STAMP ] || touch \$STAMP
if pgrep -f "[l]aya-train|[e]valuate.py|[j]udge.py|[p]ip install" >/dev/null || who | grep -q pts; then touch \$STAMP; fi
idle=\$(( (\$(date +%s) - \$(stat -c %Y \$STAMP)) / 60 ))
[ \$idle -ge $IDLE_MIN ] && shutdown -h now "laya: idle"
exit 0
IDLE
chmod +x /usr/local/bin/laya-idle
# Reset the idle clock on every boot, so a restarted box does not stop itself at once.
printf '@reboot root touch /var/tmp/laya-last-busy\n*/5 * * * * root /usr/local/bin/laya-idle\n' > /etc/cron.d/laya-idle
touch /var/tmp/laya-last-busy
EOF
}

cmd_up() {
  [ -f "$STATE" ] && die "a box already exists ($STATE). Use 'run', 'stop' or 'down'."
  cmd_check
  say ""; cmd_cost; say ""
  if [ "${LAYA_YES:-}" != "1" ]; then
    read -r -p "Start this box now? [y/N] " ok
    [ "$ok" = "y" ] || [ "$ok" = "Y" ] || die "cancelled. Nothing was created."
  fi
  local name ami myip sg vpc key_file iid
  name="laya-$(date +%Y%m%d-%H%M%S)"
  ami=$(aws_ ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)
  myip=$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')
  key_file="$HOME/.ssh/$name.pem"
  say "creating SSH key $name (saved to $key_file)"
  aws_ ec2 create-key-pair --key-name "$name" --query KeyMaterial --output text > "$key_file"
  chmod 400 "$key_file"
  vpc=$(aws_ ec2 describe-vpcs --filters Name=isDefault,Values=true --query "Vpcs[0].VpcId" --output text)
  [ "$vpc" != "None" ] || die "no default VPC in $REGION. Create one: aws ec2 create-default-vpc"
  sg=$(aws_ ec2 create-security-group --group-name "$name" --description "laya training box, SSH from one IP" --vpc-id "$vpc" --query GroupId --output text)
  aws_ ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$myip/32" >/dev/null
  say "firewall: SSH open to your IP only"
  iid=$(aws_ ec2 run-instances --image-id "$ami" --instance-type "$ITYPE" --key-name "$name" \
        --security-group-ids "$sg" --instance-initiated-shutdown-behavior stop \
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$name}]" \
        --user-data "$(user_data)" --query "Instances[0].InstanceId" --output text)
  printf 'NAME=%s\nINSTANCE_ID=%s\nSG_ID=%s\nKEY_FILE=%s\nPROFILE=%s\nREGION=%s\n' \
    "$name" "$iid" "$sg" "$key_file" "$PROFILE" "$REGION" > "$STATE"
  say "box $iid starting. Waiting for it..."
  aws_ ec2 wait instance-running --instance-ids "$iid"
  load_state
  local ip; ip=$(box_ip)
  for _ in $(seq 1 40); do ssh $(ssh_opts) ubuntu@"$ip" true 2>/dev/null && break; sleep 6; done
  say "box is up at $ip. Installing Laya (3 to 5 minutes)..."
  ssh $(ssh_opts) ubuntu@"$ip" 'bash -s' < "$ROOT/scripts/remote_setup.sh"
  say "ready. Next: scripts/aws.sh push"
}

cmd_push() {
  load_state; local ip; ip=$(box_ip)
  rsync -az -e "ssh $(ssh_opts)" --exclude .venv --exclude .git --exclude runs --exclude .laya-box "$ROOT/" ubuntu@"$ip":"$REMOTE_DIR/"
  say "pushed to the box"
}

cmd_run() {
  load_state; local ip; ip=$(box_ip)
  ssh $(ssh_opts) ubuntu@"$ip" "cd $REMOTE_DIR && source ~/laya-env/bin/activate && $*"
}

cmd_pull() {
  load_state; local ip; ip=$(box_ip)
  rsync -az -e "ssh $(ssh_opts)" ubuntu@"$ip":"$REMOTE_DIR/results/" "$ROOT/results/"
  if [ "${1:-}" = "--weights" ]; then
    rsync -az -e "ssh $(ssh_opts)" --exclude checkpoint_latest ubuntu@"$ip":"$REMOTE_DIR/runs/" "$ROOT/runs/"
  fi
  say "pulled results/ ${1:-}"
}

cmd_ssh() { load_state; ssh $(ssh_opts) ubuntu@"$(box_ip)"; }

cmd_stop() {
  load_state
  aws_ ec2 stop-instances --instance-ids "$INSTANCE_ID" >/dev/null
  say "stopping $INSTANCE_ID. The disk stays. Start it again from the AWS console, or run 'down' to delete it."
}

cmd_down() {
  load_state
  if [ "${LAYA_YES:-}" != "1" ]; then
    read -r -p "Delete box $INSTANCE_ID and its disk? Copy anything you need first (pull --weights). [y/N] " ok
    [ "$ok" = "y" ] || [ "$ok" = "Y" ] || die "cancelled"
  fi
  aws_ ec2 terminate-instances --instance-ids "$INSTANCE_ID" >/dev/null
  say "terminating $INSTANCE_ID..."
  aws_ ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
  aws_ ec2 delete-security-group --group-id "$SG_ID"
  aws_ ec2 delete-key-pair --key-name "$NAME"
  rm -f "$KEY_FILE" "$STATE"
  say "deleted the box, its disk, SSH key and firewall rule. Nothing is left billing."
}

case "${1:-}" in
  check) cmd_check ;;
  cost) cmd_cost ;;
  up) cmd_up ;;
  push) cmd_push ;;
  run) shift; cmd_run "$@" ;;
  pull) shift; cmd_pull "${1:-}" ;;
  ssh) cmd_ssh ;;
  stop) cmd_stop ;;
  down) cmd_down ;;
  *) sed -n '2,22p' "$0"; exit 1 ;;
esac
