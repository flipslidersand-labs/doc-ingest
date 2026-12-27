# 分析: doc-ingest

- 更新日: 2026-12-27
- 対象: `c21c97e`
- 結論: テスト 1,355 件が通り、途中で失敗しても旧データを残す。一番の弱点は、要約サーバーが止まっている間の取りこぼしが記録に残らず、後から拾う道も無いこと。

このファイルは、改修の前に読む指針と問題点の一覧です。数字の推移は [metrics.csv](metrics.csv)、リポの概要と現状は [README](../README.md) にあります。コードは動かしていません。書いてあるのは、リポの中身と GitHub の記録から言えることだけです。

## 指針

- Qdrant への書き換えは `doc_ingest/core/qdrant.py` の `replace_points` を通す。順番は「旧 id を取る → 新しい point を書く → 余った旧 id を消す」。先に消す処理を書かない。空の結果で呼ぶと文書の point が全部消える。文書そのものが消えたとき以外は、中身が空なら呼ばずに戻る。
- 要約に失敗したチャンクは、原文で代用しない。`DistillError` にして、前の point を残す。原文をそのまま埋め込むのは、公開文書を扱う `doc_ingest/ingest/external.py` だけ。
- `design` と `notes` の要約は `local_only=True` のまま使う。新しい取り込み元を足すときは、公開か非公開かを先に決め、非公開ならクラウドへ送らないテストを付ける。
- point id の作り方(`doc_ingest/core/ids.py`、`doc_ingest/core/doc_key.py`、`ingest_pipeline.py` の `new_id`)を変えると、既存の point が孤立する。変えるときは `scripts/migrate_repo_id.py` のような移行の道具と、適用の順番を同じ PR に入れる。
- 設定は `doc_ingest/core/config.py` の `Settings` に足し、範囲の検査も `__post_init__` に書く。モジュールから環境変数を直接読まない。`.env` と `.env.example` は開かない。
- コマンドのオプションか終了コードを変えたら、同じ PR で `docs/spec/cli.md` の英語の表と日本語要約の両方を直す(今はずれがある。R6)。
- フックの中身は `scripts/install-hooks.sh` の `SNIPPET` にある。直しても、導入済みのリポには届かない。PR に「`--uninstall` のあと入れ直す」と書く。

## 観点別の評価

| 観点 | 評価 | 根拠 |
|---|---|---|
| 目的と構成 | 良い | 入口(`cli.py`)、共通部品(`core/`)、取り込み元ごとの 5 モジュール(`ingest/`)に分かれ、コードは 3,374 行。2026-12-20 に 1 つのパッケージへまとめた。ただし設定ファイルがパッケージの外にあり、配布物では動かない(R2) |
| 正しさとテスト | 良い | main の CI で 1,355 件成功、カバレッジ 98.94%(2026-12-26 の実行ログ)。テストは 12,255 行。残る穴は、消す対象を決める `payload_values` のページ送り(R7)。検索の当たり具合を測る仕組みは見当たらない |
| 運用と監視 | 注意 | `sync` は失敗を終了コードと通知で知らせる。弱いのは、フックの取りこぼし(R1・R3)、取り込めなかったページが「変更なし」と同じ数に入ること(R4)、長い PDF が 1 か所の失敗で全部やり直しになること(R5) |
| 進み方 | 注意 | CI と関連 workflow の直近 60 件に失敗は無い。一方、open の Issue 9 件のうち 4 件が `needs-human`。そのうち #355 と #363 が待っていた #347 は閉じられ、同じ内容が #535 で入った。待つ理由はもう無い。open の PR 2 本は、どちらも 11 月から残っている |
| 文書 | 注意 | 仕様・設計・ADR・変更履歴がそろい、README は英日併記。ただし `docs/spec/cli.md` と `CLAUDE.md` に、今のコードと違う記述が残る(R6) |

## 改善点

### R1 要約を飛ばしたことを、フックの記録に残す

- 優先: 高
- 観点: 運用と監視
- 状態: 未着手
- 根拠: 要約サーバーが止まっていると、`doc_ingest/core/ingest_pipeline.py` の `_ingest_one` は全チャンクを飛ばす。`doc_ingest/cli.py` の `_exit_on_failures` は、飛ばしただけなら警告を出して終了コード 0 で終わる。`scripts/install-hooks.sh` のフックは、終了コードが 0 以外のときだけ記録を書き、標準エラーを入れた一時ファイルは消す。そのため、1 件も取り込めていなくても何も残らない
- 直し方: フックが、終了コード 0 でも「飛ばした」警告があれば同じ記録ファイルに書くようにする。文言に頼らないよう、飛ばしがあったときの専用の終了コードを `cli.py` に足し、フックで見分けるのがよい。コミットを失敗させない動きは変えない。`docs/spec/cli.md` の終了コードの表も直す
- 完了条件: 要約だけが失敗する偽の `doc-ingest` を使い、`post-commit.log` に 1 件残ることを確かめるテストが `tests/test_install_hooks.py` にある。コミットは成功のまま
- Issue: なし

### R2 配布物に取り込み元の一覧を入れ、状態の置き場所を分ける

- 優先: 高
- 観点: 目的と構成
- 状態: 未着手
- 根拠: `doc_ingest/ingest/external.py` の `SOURCES_FILE` は、パッケージの 1 つ上にある `sources/external.yaml` を指す。`pyproject.toml` が配布物に入れるのは `doc_ingest*` だけなので、wheel で入れると `sync` は一覧を開けない。実行状態の `external.state.yaml` と、`doc_ingest/core/config.py` が読む `.env` も同じ数え方で、入れた先のライブラリの場所を指してしまう。`tests/test_packaging.py` は設定ファイルを見ていない。リリース用の PR #348 の検査も、本文では `--help` が動くことまでしか確かめない。実際に wheel を作って試してはいない
- 直し方: 一覧を `doc_ingest/` の下へ移して package-data に入れ、環境変数で差し替えられるようにする。状態は `XDG_STATE_HOME` の下に置き、古い場所のファイルがあれば 1 回だけ引き継ぐ。`.env` は今の場所に加えて、パスを指定できるようにする。`scripts/` にある配備スクリプトの除外の指定も合わせる。#355 の `needs-human` は、待つ理由が消えたことを書いて外すかを人に聞く
- 完了条件: wheel を新しい仮想環境に入れ、リポの外で一覧を読めることを確かめるテストが CI で通る。#348 の検査にも同じ確認が入る
- Issue: #355

### R3 取りこぼした文書を、まとめて取り込み直せるようにする

- 優先: 中
- 観点: 運用と監視
- 状態: 未着手
- 根拠: 引数なしの `design` と `notes` が見るのは、`doc_ingest/core/git.py` の `changed_files` が返す直近 1 コミットの差分だけ。1 回失敗した文書は、次に同じファイルを変えるまで取り込まれない。`install-hooks.sh` が置くのは `post-commit` だけで、git の仕様では、pull の早送りで入った変更には動かない。全件をやり直す手段は、README にある手書きの `for` 文だけ
- 直し方: `design` と `notes` に `--all`(追跡中の対象ファイル全部)と `--since <コミット>` を足す。対象の判定は、今の `_is_design_doc` と `_is_note` を使い回す。README の `for` 文は新しいオプションに置き換える。最後に成功したコミットを覚える仕組みは、まだ入れない
- 完了条件: 3 コミット分の変更を `--since` で拾うテストと、`--all` が対象外のファイルを拾わないテストがある。README から `for f in` が消えている
- Issue: なし

### R4 `sync` で「変更なし」と「中身を取れなかった」を分ける

- 優先: 中
- 観点: 運用と監視
- 状態: 未着手
- 根拠: `doc_ingest/ingest/external.py` の `_fetch_source` は、304(変更なし)のほかに、本文が空・HTML から本文を取り出せない・本文が短すぎる場合も `skipped` を返す。後の 3 つは警告のログだけで、終了コードは 0、`failed_at` も付かない。通知では 304 と同じ「skipped」の数に入る。サイトの作りが変わって取れなくなっても、数字からは気づけない
- 直し方: `FetchResult` の状態に「中身なし」を足し、通知に別の行で出す。状態ファイルに連続回数を残し、決めた回数(例: 3 回)続いたら失敗として数える。旧 point と ETag を残す今の動きは変えない
- 完了条件: 空の本文が続くと終了コード 1 になり、304 が続いても 0 のままであることを確かめるテストが `tests/test_external.py` にある
- Issue: なし

### R5 PDF の取り込みを、1 チャンクの失敗で全部捨てないようにする

- 優先: 中
- 観点: 運用と監視
- 状態: 未着手
- 根拠: `doc_ingest/ingest/pdf.py` の `ingest_pdf` は、全チャンクの要約を 1 つのリストの中で順に作る。途中で 1 回 `DistillError` が出ると、それまでの要約もすべて捨てて終わる。チャンクは最大 1,000 個で、`DISTILL_WORKERS` も使われない。旧データは残るので壊れはしないが、長い PDF ほど最後まで通りにくい。`docs/design.md` にも、チャンクごとには受け止めないと書いてある
- 直し方: `ingest_pipeline.py` の `_distill_or_none` と `keep_extra_ids` を使い回し、失敗したチャンクだけ飛ばして旧 point を残す。全部失敗したときは終了コード 1 にする。並列数は `DISTILL_WORKERS` に合わせる。今の動きを固定している `tests/test_pdf.py` の `test_distill_failure_keeps_old_chunks` は、全部失敗した場合のテストとして残す
- 完了条件: 3 チャンクのうち 1 つだけ失敗したとき、2 つが新しくなり、1 つは旧 point が残るテストがある
- Issue: なし

### R6 仕様書とコードのずれを直し、ずれたら落ちるテストを足す

- 優先: 中
- 観点: 文書
- 状態: 未着手
- 根拠: `docs/spec/cli.md` には、`sync --prune` が無い。`-v` の対象は移動前の名前(`core`・`ingest`・`cli`)のまま。`search` と `list` は接続エラーでトレースバックが出ると書いてあるが、`cli.py` は 1 行のエラーに直している。`GIT_*` を外す場所も `doc_key.py` とあるが、今は `core/git.py`。`CLAUDE.md`・`README.md`・`docs/design.md` には、フックが `.env` を解析するという記述が残るが、今のフックは読まない。`sources/external.yaml` の `check_interval` は、読むコードが無い
- 直し方: 上の記述を今のコードに合わせ、`check_interval` は一覧と文書から消す。click の定義からコマンドとオプションの名前を取り出し、`docs/spec/cli.md` に全部あるかを見るテストを `tests/` に足す
- 完了条件: そのテストが通り、`--prune` の行を消すと落ちる。`git grep check_interval -- sources doc_ingest tests docs/design.md` が 0 件
- Issue: #312(フックの `.env` の記述だけ、受け箱に残っている)

### R7 消す対象を決める `payload_values` のテストを足す

- 優先: 中
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `sync --prune` は、`doc_ingest/core/qdrant.py` の `payload_values` が返す URL の一覧をもとに point を消す。直接のテストは `tests/test_qdrant.py` に 1 本あるが、絞り込みの条件だけを見ていて、返す件数は 1 ページ分。2 ページ目へ進むこと、文字列でない値を除くことは確かめていない。コレクションが無いときの行は、CI のカバレッジでも未実行(194 行目)。`tests/test_external.py` の `--prune` のテストは、この関数を偽物に置き換えている
- 直し方: `tests/test_qdrant.py` に、2 ページの結果・値の欠けた記録・コレクションなしの 3 本を足す。コードは変えない。#522 の本文にある「テストが無い」は古いので、今ある 1 本と重ねない
- 完了条件: 3 本が通り、`offset` を渡す処理を消すと落ちる
- Issue: #522

### R8 要約の入力と出力が途中で切れたら、分かるようにする

- 優先: 低
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `doc_ingest/ingest/arxiv.py` は PDF の本文を「要約に渡す最大文字数」として 8,000 字まで取り出すが、`doc_ingest/core/distiller.py` の `distill_paper` が使うのは先頭 3,000 字だけ。ブログの本文も 5,000 字で切り、どちらも警告が無い。出力側も、`_local` と `_anthropic` は本文が空のときしか打ち切りを見ない。Anthropic の上限は 300 トークンなので、文の途中で切れた要約がそのまま保存されることがある。実際に起きた回数は未確認
- 直し方: 文字数の上限を `distiller.py` に 1 つだけ置き、`arxiv.py` はそれを使う。入力を切ったら、文字数を付けて警告を出す。`finish_reason` が `length`、`stop_reason` が `max_tokens` のときは、上限を上げて 1 回だけやり直し、だめなら `DistillError` にする
- 完了条件: 打ち切りの応答を返す偽物で、切れた要約が保存されないことを確かめるテストが、ローカルと Anthropic の両方にある。`arxiv.py` に `8000` が残っていない
- Issue: なし

### R9 依存の版を固定し、テストした組み合わせで動かす

- 優先: 低
- 観点: 正しさとテスト
- 状態: 未着手
- 根拠: `pyproject.toml` の依存 9 個のうち、上限があるのは `pymupdf` だけ。`uv.lock` は `.gitignore` に入っている。`scripts/` にある配備スクリプトは、動かす先で `pip install -e .` を実行するので、入る版は実行した日で変わる。CI で通った組み合わせと同じになる保証が無い。CI 側の入れ方は、別のリポの共通 workflow にあり未確認
- 直し方: `uv.lock` を追跡に入れ、配備のスクリプトは lock から作った一覧で入れる。`.github/workflows/deps-audit.yml` の「lock が無いので `--frozen` は使えない」という注記と手順も合わせて直す。更新は `.github/dependabot.yml` に任せる
- 完了条件: `uv lock --check` が CI で通り、`git ls-files uv.lock` が 1 件を返す。配備のスクリプトが lock の版で入れる
- Issue: なし
