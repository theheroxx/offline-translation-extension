use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TranslationPair {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Default)]
pub struct DatasetStats {
    pub matched_files: usize,
    pub loaded_files: usize,
    pub invalid_utf8_files: usize,
    pub missing_pairs: usize,
    pub line_mismatches: usize,
    pub empty_pairs: usize,
    pub total_pairs: usize,
}

fn collect_language_files(
    directory: &Path,
    extension: &str,
    files: &mut BTreeMap<PathBuf, PathBuf>,
) -> io::Result<()> {
    if !directory.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Dataset directory not found: {}", directory.display()),
        ));
    }

    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();

        if path.is_dir() {
            collect_language_files(&path, extension, files)?;
            continue;
        }

        if path.extension().and_then(|ext| ext.to_str()) != Some(extension) {
            continue;
        }

        let relative_path = path
            .strip_prefix(directory)
            .map_err(io::Error::other)?
            .to_path_buf();

        files.insert(relative_path, path);
    }

    Ok(())
}

pub fn load_dataset<P: AsRef<Path>>(
    split_dir: P,
) -> io::Result<(Vec<TranslationPair>, DatasetStats)> {
    let split_dir = split_dir.as_ref();

    let mut source_files = BTreeMap::new();
    let mut target_files = BTreeMap::new();

    collect_language_files(split_dir, "en", &mut source_files)?;
    collect_language_files(split_dir, "fa", &mut target_files)?;

    let mut stats = DatasetStats::default();
    let mut pairs = Vec::new();

    let mut source_paths = source_files.keys().cloned().collect::<Vec<_>>();
    source_paths.sort();

    for source_relative_path in source_paths {
        let Some(source_path) = source_files.get(&source_relative_path) else {
            continue;
        };

        let mut target_relative_path = source_relative_path.clone();
        target_relative_path.set_extension("fa");

        let Some(target_path) = target_files.get(&target_relative_path) else {
            stats.missing_pairs += 1;

            eprintln!(
                "Skipping unmatched source file: {}",
                source_path.display()
            );

            continue;
        };

        stats.matched_files += 1;

        let source_content = match fs::read_to_string(source_path) {
            Ok(content) => content,
            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                stats.invalid_utf8_files += 1;

                eprintln!(
                    "Skipping invalid UTF-8 source file: {}",
                    source_path.display()
                );

                continue;
            }
            Err(error) => return Err(error),
        };

        let target_content = match fs::read_to_string(target_path) {
            Ok(content) => content,
            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                stats.invalid_utf8_files += 1;

                eprintln!(
                    "Skipping invalid UTF-8 target file: {}",
                    target_path.display()
                );

                continue;
            }
            Err(error) => return Err(error),
        };

        let source_lines = source_content.lines().collect::<Vec<_>>();
        let target_lines = target_content.lines().collect::<Vec<_>>();

        if source_lines.len() != target_lines.len() {
            stats.line_mismatches += 1;

            eprintln!(
                "Skipping mismatched files: {} | {}",
                source_path.display(),
                target_path.display()
            );

            eprintln!(
                "English lines: {} | Persian lines: {}",
                source_lines.len(),
                target_lines.len()
            );

            continue;
        }

        stats.loaded_files += 1;

        for (source, target) in source_lines.iter().zip(target_lines.iter()) {
            let source = source.trim();
            let target = target.trim();

            if source.is_empty() || target.is_empty() {
                stats.empty_pairs += 1;
                continue;
            }

            pairs.push(TranslationPair {
                source: source.to_string(),
                target: target.to_string(),
            });
        }
    }

    stats.total_pairs = pairs.len();

    println!("========================================");
    println!("DATASET LOADING REPORT");
    println!("========================================");
    println!("Directory:          {}", split_dir.display());
    println!("Matched file pairs: {}", stats.matched_files);
    println!("Loaded file pairs:  {}", stats.loaded_files);
    println!("Invalid UTF-8:      {}", stats.invalid_utf8_files);
    println!("Missing pairs:      {}", stats.missing_pairs);
    println!("Line mismatches:    {}", stats.line_mismatches);
    println!("Empty pairs:        {}", stats.empty_pairs);
    println!("Translation pairs:  {}", stats.total_pairs);
    println!("========================================");

    Ok((pairs, stats))
}
