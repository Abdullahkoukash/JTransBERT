# binary-BERT


### Step 1: Create environment without Pip
```bash
python3 -m venv venv --without-pip

```
### Step 2: Activate environment

```bash
source venv/bin/activate

```
### Step 3: Manually install Pip
```bash
wget https://bootstrap.pypa.io/get-pip.py

```
```bash
python get-pip.py

```


Delete the installation file:

```bash
rm get-pip.py

```

Check if `pip` is available:

```bash
pip list
```

Install packages:
```bash
pip install -r binAI/requirements.txt
```