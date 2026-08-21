@echo off
if not exist data mkdir data
echo Downloading DataCo dataset...
powershell -Command Invoke-WebRequest -Uri https://raw.githubusercontent.com/devkoustavdas/supply-chain-and-sales-analysis/main/DataCoSupplyChainDataset.csv -OutFile data\DataCoSupplyChainDataset.csv
echo Download complete.
dir data
