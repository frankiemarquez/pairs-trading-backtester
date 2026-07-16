This folder contains real daily OHLC price data for MSFT and INTC
(2006-01-03 to 2017-12-29), used by main_real_data.py.

Source: DJIA historical stock price dataset, originally sourced via
pandas_datareader from Google Finance / Yahoo Finance, redistributed at
https://github.com/szrlee/Stock-Time-Series-Analysis

Format expected by data_loader.load_csv_pair(): columns "Date" and "Close".
The raw files here retain their original OHLCV format; load_csv_pair()
reads only the two needed columns.
