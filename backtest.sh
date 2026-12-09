rm user_data/backtest_results/*

# freqtrade download-data -c 'user_data/other_configs/config-static-btc-futures.json' -t 5m 15m 30m 1h 2h 4h 1d --new-pairs-days 2500

#freqtrade backtesting --config user_data/other_configs/config-static-btc-futures.json --strategy-path ../freqtrade_strategies/ --timerange=20200201- --strategy Sate_btc_30m_1a --fee 0.001 --stake-amount 500 --dry-run-wallet 200000 --cache none --breakdown month

#freqtrade backtesting --config user_data/other_configs/config-static-usdt-futures-mc-cg-combined.json --strategy-path ../freqtrade_strategies/ --timerange=20250101- --strategy Noken_1x_30m_1f1_new --fee 0.001 --stake-amount 500 --dry-run-wallet 200000 --cache none --breakdown month

#freqtrade lookahead-analysis --config user_data/other_configs/config-static-usdt-futures-mc-cg-combined.json --strategy-path ../freqtrade_strategies/ --timerange=20250201- --strategy Rsiqui --fee 0.001 --targeted-trade-amount 10

#freqtrade lookahead-analysis --config user_data/other_configs/config-static-btc-futures-wildcard.json --strategy-path ../freqtrade_strategies/ --timerange=20220201-20230201 --strategy Rsiqui --fee 0.001 --targeted-trade-amount 10 --timeframe 15m

# freqtrade recursive-analysis --config user_data/other_configs/config-static-btc-futures-wildcard.json --strategy-path ../freqtrade_strategies/ --timerange=20220301-20250501 --strategy Rsiqui

COLUMNS=400 freqtrade backtesting --config user_data/other_configs/config-static-btc-futures.json --strategy-path /home/stash/freqtrade_strategies/ --timerange=20200201- --strategy Matoa_btc_30m --fee 0.001 --stake-amount 100 --dry-run-wallet 1000 --breakdown month --cache none --no-color | tee backtest-report.txt