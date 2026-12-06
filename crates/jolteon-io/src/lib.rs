//! Host-selected directories for file-backed jobs. Keep directory handles open across operations.
pub use cap_std::fs::Dir;
use std::borrow::Cow;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub fn open_root(path: &Path) -> io::Result<Dir> {
    Dir::open_ambient_dir(path, cap_std::ambient_authority())
}

pub fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// References are relative to the declaring asset. With a host root, the root confines every
/// lookup, including symlinks and references to sibling texture directories. Without one
/// (a file the user named on the command line), references resolve like ordinary paths.
pub struct ResourceDir {
    root: Option<Dir>,
    base: PathBuf,
}

impl ResourceDir {
    pub fn for_asset(root: &Dir, asset: &Path) -> io::Result<Self> {
        Ok(Self {
            root: Some(root.try_clone()?),
            base: parent(asset).to_owned(),
        })
    }
    /// Unconfined resolution next to `asset`, for paths the user passed directly.
    pub fn ambient(asset: &Path) -> Self {
        Self {
            root: None,
            base: parent(asset).to_owned(),
        }
    }
    pub fn read(&self, reference: impl AsRef<Path>) -> io::Result<Vec<u8>> {
        let path = self.base.join(reference);
        match &self.root {
            Some(root) => root.read(path),
            None => std::fs::read(path),
        }
    }
    /// Size in bytes of a referenced file.
    pub fn size(&self, reference: impl AsRef<Path>) -> io::Result<u64> {
        let path = self.base.join(reference);
        match &self.root {
            Some(root) => root.metadata(path).map(|m| m.len()),
            None => std::fs::metadata(path).map(|m| m.len()),
        }
    }
    /// Read a glTF URI reference. URIs are percent-encoded (`bark%20diffuse.png`); a file whose
    /// name literally contains the escape is still found.
    pub fn read_uri(&self, uri: &str) -> io::Result<Vec<u8>> {
        self.with_uri(uri, |path| self.read(path))
    }
    pub fn uri_size(&self, uri: &str) -> io::Result<u64> {
        self.with_uri(uri, |path| self.size(path))
    }
    fn with_uri<T>(&self, uri: &str, f: impl Fn(&str) -> io::Result<T>) -> io::Result<T> {
        let decoded = percent_decode(uri);
        match f(&decoded) {
            Err(e) if e.kind() == io::ErrorKind::NotFound && decoded != uri => f(uri),
            result => result,
        }
    }
}

/// Decode `%XX` escapes. Malformed escapes and non-UTF-8 results keep the original text.
pub fn percent_decode(uri: &str) -> Cow<'_, str> {
    if !uri.contains('%') {
        return Cow::Borrowed(uri);
    }
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        match (bytes[i], bytes.get(i + 1).copied().and_then(hex), bytes.get(i + 2).copied().and_then(hex)) {
            (b'%', Some(hi), Some(lo)) => {
                out.push((hi * 16 + lo) as u8);
                i += 3;
            }
            (b, _, _) => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_or(Cow::Borrowed(uri), Cow::Owned)
}

pub fn publish(root: &Dir, path: &Path, data: &[u8], overwrite: bool) -> io::Result<()> {
    publish_with(root, path, overwrite, |file| file.write_all(data))
}

pub fn publish_with<T>(
    root: &Dir,
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut std::fs::File) -> io::Result<T>,
) -> io::Result<T> {
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("expected a filename"))?;
    let directory = parent(path);
    let dest = match root.open_dir(directory) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            root.create_dir_all(directory)?;
            root.open_dir(directory)?
        }
        result => result?,
    };
    if dest.symlink_metadata(name).is_ok_and(|m| m.is_symlink()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "output is a symlink",
        ));
    }
    let staging = cap_tempfile::tempdir_in(&dest)?;
    let mut file = staging.create("output")?.into_std();
    let result = write(&mut file)?;
    file.sync_all()?;
    drop(file);
    if overwrite {
        staging.rename("output", &dest, name)?;
        return Ok(result);
    }
    match staging.hard_link("output", &dest, name) {
        Ok(()) => Ok(result),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(e),
        // Some filesystems (exFAT, FAT, some network shares) have no hard links. Claim the
        // name exclusively instead, so an existing output is still never replaced.
        Err(_) => {
            let options = cap_std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .clone();
            let mut out = dest.open_with(name, &options)?.into_std();
            let copied = io::copy(&mut staging.open("output")?.into_std(), &mut out)
                .and_then(|_| out.sync_all());
            if let Err(e) = copied {
                drop(out);
                let _ = dest.remove_file(name);
                return Err(e);
            }
            Ok(result)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decoding_keeps_malformed_and_literal_names() {
        assert_eq!(percent_decode("bark%20diffuse.png"), "bark diffuse.png");
        assert_eq!(percent_decode("caf%C3%A9.png"), "café.png");
        assert_eq!(percent_decode("100%.png"), "100%.png");
        assert_eq!(percent_decode("bad%zz.png"), "bad%zz.png");
        assert_eq!(percent_decode("%FF.png"), "%FF.png");
        let dir = std::env::temp_dir().join(format!("jolteon-io-uri-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("literal%20name.png"), b"x").unwrap();
        let resources = ResourceDir::for_asset(&open_root(&dir).unwrap(), Path::new("a.gltf")).unwrap();
        assert_eq!(resources.read_uri("literal%20name.png").unwrap(), b"x");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Publish related files under a new directory with a single rename.
pub fn publish_directory(root:&Dir, path:&Path, assemble:impl FnOnce(&Dir)->io::Result<()>) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64,Ordering};
    static SEQUENCE:AtomicU64=AtomicU64::new(0);
    let name=path.file_name().ok_or_else(||io::Error::other("expected a directory name"))?;
    let parent=parent(path);
    root.create_dir_all(parent)?;
    let dest=root.open_dir(parent)?;
    match dest.symlink_metadata(name){
        Ok(_)=>return Err(io::Error::new(io::ErrorKind::AlreadyExists,"package directory already exists")),
        Err(e) if e.kind()==io::ErrorKind::NotFound=>{},
        Err(e)=>return Err(e),
    }
    let temp=loop{
        let candidate=format!(".jolteon-package-{}-{}",std::process::id(),SEQUENCE.fetch_add(1,Ordering::Relaxed));
        match dest.create_dir(&candidate){
            Ok(())=>break candidate,
            Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>continue,
            Err(e)=>return Err(e),
        }
    };
    let staging=dest.open_dir(&temp)?;
    let result=assemble(&staging).and_then(|()|dest.rename(&temp,&dest,name));
    if result.is_err(){staging.remove_open_dir_all()?;}
    result
}
