fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::path::PathBuf::from(std::env::var("OUT_DIR")?);
    tonic_prost_build::configure()
        .file_descriptor_set_path(output.join("vox_descriptor.bin"))
        .compile_protos(&["../../../proto/vox.proto"], &["../../../proto"])?;
    Ok(())
}
