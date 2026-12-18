# Folder manifest SHA-256

This is the recipe behind the installed 0.4.41 folder manifest
`b3ef31a66d235b1bb04398388b99ce70682ee74f259aaf852737ac2348243f0e` (12 files).

## Included files

Every regular file anywhere under the folder, including files in subfolders.
Directories are not entries. There is no exclusion list.

## Path normalisation

For each file, take its path relative to the folder root and replace every
backslash with a forward slash. Do not change case, and do not add a leading
`./` or slash.

## Line format

One line per file:

```
<sha256 of file contents, lowercase hex>  <normalised relative path>
```

That is two ASCII spaces between the hash and the path.

## Order

Sort the lines in ordinal byte order (case-sensitive comparison of the whole
line).

## Hash input

Join the sorted lines with LF (`\n`), and end the last line with LF too.
Encode the result as UTF-8. The manifest is the lowercase hex SHA-256 of those
bytes.

## Command (PowerShell)

```powershell
function Get-FolderManifest([string]$dir) {
    $dir = (Resolve-Path $dir).Path.TrimEnd('\')
    $lines = Get-ChildItem -LiteralPath $dir -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($dir.Length + 1).Replace('\', '/')
        "$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLower())  $rel"
    } | Sort-Object -CaseSensitive
    $text = ($lines -join "`n") + "`n"
    $sha = [Security.Cryptography.SHA256]::Create()
    ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text))) -replace '-', '').ToLower()
}
Get-FolderManifest "$env:LOCALAPPDATA\Programs\Disc Library\0.4.41"
```

## Reference tool (Rust, standard library only)

```sh
rustc --edition=2021 -O tools/folder_manifest.rs -o folder_manifest
./folder_manifest "<folder>"
```

It prints the manifest hash, the file count and every sorted line.
