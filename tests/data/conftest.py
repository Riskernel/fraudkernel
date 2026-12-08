"""Tiny hand-written files in each dataset's column layout. None of it is an excerpt of the real data."""

# ruff: noqa: E501  (the fixture rows are long literal lines)
from __future__ import annotations

from pathlib import Path

import pytest

ULB_ARFF = """@relation creditcard

@attribute Time numeric
@attribute V1 numeric
@attribute V2 numeric
@attribute Amount numeric
@attribute Class {'0','1'}

@data
30,0.5,-0.25,12.5,'0'
0,-1.25,0.75,100,'0'
7200,1.5,0.125,3.75,'1'
"""

ULB_CSV = """Time,V1,V2,Amount,Class
30,0.5,-0.25,12.5,0
0,-1.25,0.75,100,0
7200,1.5,0.125,3.75,1
"""

PAYSIM_CSV = """step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud
2,TRANSFER,500.0,C1,500.0,0.0,C2,0.0,500.0,1,0
1,PAYMENT,20.5,C1,900.0,879.5,M9,0.0,0.0,0,0
3,CASH_OUT,500.0,C2,500.0,0.0,C7,10.0,510.0,0,0
"""

SPARKOV_KAGGLE_CSV = """,trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,is_fraud
0,2019-01-01 00:00:18,1001,fraud_Alpha,misc_net,4.97,Jane,Doe,F,0
1,2019-01-01 00:00:44,1002,fraud_Beta,grocery_pos,107.23,John,Roe,M,0
2,2019-01-01 01:30:00,1001,fraud_Beta,misc_net,250.0,Jane,Doe,F,1
"""

SPARKOV_GEN_TX = """ssn|cc_num|first|last|trans_num|trans_date|trans_time|unix_time|category|amt|is_fraud|merchant
111|2001|Ann|Poe|a1|2020-02-01|08:00:00|1|travel|10.0|0|shop_x
111|2001|Ann|Poe|a2|2020-02-01|07:00:00|2|travel|20.0|1|shop_y
"""

SPARKOV_GEN_TX2 = """ssn|cc_num|first|last|trans_num|trans_date|trans_time|unix_time|category|amt|is_fraud|merchant
222|2002|Bob|Poe|b1|2020-02-02|09:00:00|3|travel|30.0|0|shop_x
"""

SPARKOV_GEN_CUSTOMERS = """ssn|cc_num|first|last|gender
111|2001|Ann|Poe|F
"""

TABFORMER_CSV = """User,Card,Year,Month,Day,Time,Amount,Use Chip,Merchant Name,Merchant City,Is Fraud?
0,0,2002,9,1,06:21,$134.09,Swipe Transaction,3527213246127876953,La Verne,No
1,0,2002,9,1,06:42,$-5.00,Swipe Transaction,-727612092139916043,Monterey Park,No
0,1,2002,8,31,23:59,"$1,200.50",Online Transaction,3527213246127876953,ONLINE,Yes
"""

AML_CSV = """Timestamp,From Bank,Account,To Bank,Account.1,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 00:20,10,800A,10,800B,3195403.0,US Dollar,3195403.0,US Dollar,Reinvestment,0
2022/09/01 00:05,20,900A,10,800A,1000.5,Euro,1200.25,US Dollar,Cheque,1
2022/09/01 00:10,10,800B,20,900A,50.0,US Dollar,50.0,US Dollar,ACH,0
"""

GFG_NORMAL_1 = """tx_id,src_id,dst_id,amount,timestamp,embedding
t1,A,B,10.5,2024-01-01 10:00:00,"[0.1, 0.2]"
t2,B,C,20.0,2024-01-01 09:00:00,"[0.3, 0.4]"
"""

GFG_NORMAL_2 = """tx_id,src_id,dst_id,amount,timestamp,embedding
t3,C,A,5.0,2024-01-02 10:00:00,"[0.5, 0.6]"
t4,D,E,7.0,2024-01-02 11:00:00,"[0.7, 0.8]"
"""

GFG_RING = """tx_id,src_id,dst_id,amount,timestamp,embedding
t2,B,C,20.0,2024-01-01 09:00:00,"[0.3, 0.4]"
r1,X,Y,900.0,2024-01-03 03:00:00,"[0.9, 1.0]"
"""


def _put(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    """Every fixture file, by a short key. Folder datasets are keyed by their folder."""
    src = tmp_path / "src"
    out = {
        "ulb_arff": _put(src / "ulb_sample.arff", ULB_ARFF),
        "ulb_csv": _put(src / "creditcard.csv", ULB_CSV),
        "paysim": _put(src / "paysim.csv", PAYSIM_CSV),
        "sparkov": _put(src / "fraudTrain.csv", SPARKOV_KAGGLE_CSV),
        "tabformer": _put(src / "card_transaction.v1.csv", TABFORMER_CSV),
        "amlworld": _put(src / "HI-Small_Trans.csv", AML_CSV),
    }
    gen = src / "sparkov_gen"
    _put(gen / "a_transactions.csv", SPARKOV_GEN_TX)
    _put(gen / "b_transactions.csv", SPARKOV_GEN_TX2)
    _put(gen / "customers.csv", SPARKOV_GEN_CUSTOMERS)
    out["sparkov_gen"] = gen
    gfg = src / "gfg_data"
    _put(gfg / "transactions" / "tx_1.csv", GFG_NORMAL_1)
    _put(gfg / "transactions" / "tx_2.csv", GFG_NORMAL_2)
    _put(gfg / "fraud" / "transactions_fraud_rings.csv", GFG_RING)
    out["gfg"] = gfg
    return out
