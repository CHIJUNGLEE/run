# harness — ノートブックを外から回すための最小基盤

```
harness/
  base_run.py     初回: base.pkl を作る（≈1分 + DL）
  cli.py          一覧 / 数値確認 / smoke 起動
  core/           paths.py  runner.py  context.py  mrr_tools.py
  cells/          ノートブックのコードセルを逐語コピーした cell_NN.py
  experiments/    検証・テストの実行（結果は cache/ へ）
  builders/       add_sectionN.py — ノートブックへ §N を追記
  smoke/          smoke_sectionN.py — §N を再実行して PASSED/FAILED
  cache/          base.pkl と結果（git 管理外）
```

## 使い方
```bash
cd /home/user/webapp
python3 harness/cli.py list                       # 何があるか
python3 harness/cli.py show exp_mrr_test         # キャッシュ JSON の主要値
python3 harness/cli.py smoke 10                  # §10 を再実行
```
新しい実験を足すときは `docs/AGENT_GUIDE.md` §4 のひな型をコピーすること。
パスは必ず `harness.core.paths` から取る（他で直書きしない）。
