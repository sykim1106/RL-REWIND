#!/bin/bash
# usage: bash make_ablation_jobs.sh <algo>   -> jobs_abl.txt (v2 full config minus one component per row)
A=$1
B="--steps 1000000 --eval-every 100000 --pool ../cache/pool_all.npz --cfg grad_obs=true grad_inst=true rew_scale=10 inst_norm=scale"
cat > jobs_abl.txt <<EOT
--algo $A --name abl_sparse     $B shaped=false
--algo $A --name abl_notrust    $B lam_trust=0
--algo $A --name abl_nograd     --steps 1000000 --eval-every 100000 --pool ../cache/pool_all.npz --cfg grad_obs=false rew_scale=10 inst_norm=scale
--algo $A --name abl_smalldata  --steps 1000000 --eval-every 100000 --pool ../cache/pool.npz --cfg grad_obs=true grad_inst=true rew_scale=10 inst_norm=scale
--algo $A --name abl_noriskobs  $B risk_obs=false
--algo $A --name abl_nooppr     $B opp_rand=false
--algo $A --name abl_nophys     $B physics=false
--algo $A --name abl_instnone   $B instr=none
--algo $A --name abl_dmax75     $B dmax=75
--algo $A --name abl_dmax300    $B dmax=300
--algo $A --name abl_laminst2   $B lam_inst=2.0
--algo $A --name abl_norewscale --steps 1000000 --eval-every 100000 --pool ../cache/pool_all.npz --cfg grad_obs=true grad_inst=true rew_scale=1 inst_norm=scale
EOT
echo wrote jobs_abl.txt for $A
