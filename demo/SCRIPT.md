# Script — "cipherid", Subconscious demo (~2:35)

All terminal output is the tool's real output (`demo/vigenere.txt`, `demo/autokey.txt`, seed 11).

---

**[0:00 · FACE CAM — intro]**
Hi, I'm Swara. Before anyone can break an intercepted message, they have to answer a simpler question: *which cipher scrambled it?* With a long message, that's easy. With twenty letters, it's genuinely hard — and no one I could find had measured how hard.
So that became my research project. For a set of classic ciphers, I worked out mathematically the best accuracy *any* method could reach at each message length — and it turned out standard machine learning leaves almost a third of that on the table, because it never tries to decrypt.
cipherid is the tool I built from that finding. It covers six classic cipher families — from Caesar shifts to Playfair to transposition — and it doesn't just guess. It tests each guess by decrypting, says "too short to tell" when the message can't support an answer, and flags ciphers it has never seen.

**[0:35 · TERMINAL — too short]** `bin/cipherid identify QNXEPKTMDCGN`
```
  verdict: TOO SHORT TO TELL
  affine texts are usually identified reliably from ~16 letters
```
Twelve letters. Instead of bluffing, it says: too short to tell — and how many letters it would need.

**[0:50 · TERMINAL — correct]** `bin/cipherid identify "$(cat demo/vigenere.txt)"`
```
  verdict: vigenere
  key DU
  plaintext: THEENEMYWILLATTACKTHENORTHERNBRIDGEATDAWN...
```
Seventy-six letters: Vigenère. And it doesn't just label it — it finds the key and recovers the message.

**[1:05 · TERMINAL — unknown]** `bin/cipherid identify "$(cat demo/autokey.txt)"` *(zoom on the classifier line)*
```
  verdict: NO KNOWN FAMILY FITS
  classifier: vigenere 1.00 ...
  ...but no vigenere key decrypts it to English
```
This one's a cipher it never trained on. The classifier inside is 100% sure it's Vigenère — and wrong. *(beat)* But no Vigenère key decrypts it to English, so the tool says: no known family fits.

**[1:25 · CODE — identification]** `cipherid/tool.py:200` (`identify`)
In thirty lines: the classifier guesses from the statistics, hard rules cross off impossible ciphers, and then — instead of trusting the guess — the tool *tests* it by decrypting. If the result doesn't read like English, it won't answer.

**[1:40 · CODE — search]** `cipherid/tool.py:62-71` → `cipherid/reference.py:169-184`
When the keys can be counted, it tries every one. When there are 26-factorial of them, it uses simulated annealing: a random search that accepts some bad moves early so it doesn't get stuck.

**[1:55 · CARD `demo/visuals/gap.png` — the finding]**
This is the result behind it. At twenty letters, 99.7% is achievable — standard machine learning gets 70%. The gap is the attempted decryption, which is exactly what cipherid does.

**[2:10 · FACE CAM — why I'm proud]**
I first presented this at RISE, rebuilt it over the last few months after finding real flaws in my own first version, and I'm now presenting it at the Boston Undergraduate Colloquium and writing it up as a research paper. I'm proud of it because every time it broke, I dug in until I understood why.
Thanks for watching. I'd end with a cipher joke… but my tool says it's too short to tell.

---

**Notes**
- Edit: cut every wait; punch in on each verdict line; burned-in captions.
- Pause one beat after "and wrong".
- Optional extra card: `demo/visuals/pipeline.png` for 3 s under the identification line.
