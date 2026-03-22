# Manual GitHub Upload - Step by Step

## 🔧 URGENT: Fix Applied

The remote URL was corrupted and has been **reset**. Now follow these steps:

---

## Method 1: Manual with Token (Most Reliable)

### Step 1: Create Repository on GitHub (if not exists)

1. Go to: https://github.com/new
2. Repository name: `cudf-ta-lib`
3. Make it **Public**
4. Click **Create repository**

### Step 2: Get Your Token

1. Go to: https://github.com/settings/tokens
2. Generate new token (classic)
3. Name: `cudf-ta-lib-upload`
4. Check only: **repo**
5. Generate and **COPY** the token

### Step 3: Push with Token (Manual)

```bash
cd /home/goki/Desktop/ta/cudf-ta-lib

# Set your token as a variable (replace XXXXX with your actual token)
TOKEN="ghp_XXXXXXXXXXXXXXXXXXXXXXXX"

# Push using the token inline
git push https://goki75:${TOKEN}@github.com/goki75/cudf-ta-lib.git main

# If that fails, try this alternative:
# git push https://goki75:${TOKEN}@github.com/goki75/cudf-ta-lib.git HEAD:main
```

---

## Method 2: Using Git Credential Helper

```bash
# Store credentials temporarily
git config --global credential.helper cache

# Try to push
git push -u origin main

# When prompted:
# Username: goki75
# Password: <paste your token here>
```

---

## Method 3: Using .netrc File

Create a file at `~/.netrc`:

```
machine github.com
login goki75
password YOUR_TOKEN_HERE
```

Then:
```bash
chmod 600 ~/.netrc
cd /home/goki/Desktop/ta/cudf-ta-lib
git push -u origin main
```

---

## Method 4: GitHub CLI (Easiest if installed)

```bash
# Install gh if not present
sudo apt install gh

# Login to GitHub
gh auth login

# Create and push repo
gh repo create goki75/cudf-ta-lib --public --source=. --push
```

---

## Method 5: Upload via Web Interface (Last Resort)

If command line keeps failing:

1. Create repo on GitHub: https://github.com/new
2. Zip your local repository:
   ```bash
   cd /home/goki/Desktop/ta/cudf-ta-lib
   zip -r ../cudf-ta-lib.zip . -x "*.git*"
   ```
3. On GitHub, upload the zip file
4. Or use GitHub Desktop: https://desktop.github.com/

---

## ⚠️ Important Notes

### Token Issues
- Make sure you're copying the **entire** token (it's long)
- Token should start with `ghp_`
- Don't include any spaces
- Don't add quotes around the token when using it

### Special Characters in Token
If your token has special characters, they might need escaping:
```bash
# If token has special chars, wrap in quotes
TOKEN="your-token-here"
git push https://goki75:${TOKEN}@github.com/goki75/cudf-ta-lib.git main
```

### Verification Commands
```bash
# Check your remote
git remote -v

# Should show:
# origin  https://github.com/goki75/cudf-ta-lib.git (fetch)
# origin  https://github.com/goki75/cudf-ta-lib.git (push)

# If it shows something different, reset it:
git remote remove origin
git remote add origin https://github.com/goki75/cudf-ta-lib.git
```

---

## 🎯 RECOMMENDED: One-Time Manual Push

**Most users succeed with this method:**

```bash
cd /home/goki/Desktop/ta/cudf-ta-lib

# 1. Ensure remote is correct
git remote remove origin 2>/dev/null
git remote add origin https://github.com/goki75/cudf-ta-lib.git

# 2. Store credentials
git config --global credential.helper cache

# 3. Push (will prompt for credentials)
git push -u origin main

# 4. When prompted:
#    Username: goki75
#    Password: <paste your Personal Access Token here>
```

The credential helper will cache your token for 15 minutes.

---

## ❓ Still Failing?

Check these:
1. Does the repo exist? https://github.com/goki75/cudf-ta-lib
2. Is your token expired? https://github.com/settings/tokens
3. Does your token have 'repo' scope?
4. Are you using the right username? (goki75)

### Get Help
```bash
# Show debug info
git remote -v
git config --list | grep remote
git status

# Test GitHub connection
curl -H "Authorization: token YOUR_TOKEN" https://api.github.com/user
```

---

## ✅ Success Indicators

After successful push:
```
Enumerating objects: 156, done.
Counting objects: 100% (156/156), done.
Delta compression using up to 8 threads
Compressing objects: 100% (145/145), done.
Writing objects: 100% (156/156), 1.2 MiB | 5.2 MiB/s, done.
Total 156 (delta 20), reused 0 (delta 0)
To https://github.com/goki75/cudf-ta-lib.git
 * [new branch]      main -> main
Branch 'main' set up to track 'origin/main'.
```

Then visit: **https://github.com/goki75/cudf-ta-lib**

Your code is ready - just need to authenticate properly! 💪
