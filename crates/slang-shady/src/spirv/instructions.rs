//! Representation for a SPIR-V instruction

use spirv::Op;

use crate::spirv::error::SpirvError;

/// Minimum SPIR-V required = 1.4
pub(super) const MIN_VERSION: u32 = 0x0001_0400;

/// The words before the first instruction.
const HEADER_LEN: usize = 5;

/// One instruction with a known opcode.
pub(super) struct SpirvInstr<'a> {
    pub op: Op,
    /// The whole instruction, its first word included.
    words: &'a [u32],
}

impl<'a> SpirvInstr<'a> {
    /// The word at `n`, the opcode's word being 0.
    pub fn arg(&self, n: usize) -> Result<u32, SpirvError> {
        self.words
            .get(n)
            .copied()
            .ok_or(SpirvError::Truncated { op: self.op })
    }

    /// The words from `n` to the end.
    pub fn args_from(&self, n: usize) -> Result<&'a [u32], SpirvError> {
        self.words
            .get(n..)
            .ok_or(SpirvError::Truncated { op: self.op })
    }

    /// The nul-terminated string packed from the word at `n`, with the index of the word after it.
    pub fn string(&self, n: usize) -> Result<(String, usize), SpirvError> {
        let mut bytes = Vec::new();
        for (i, word) in self.args_from(n)?.iter().enumerate() {
            for byte in word.to_le_bytes() {
                if byte == 0 {
                    return Ok((String::from_utf8(bytes)?, n + i + 1));
                }
                bytes.push(byte);
            }
        }
        Err(SpirvError::UnterminatedName)
    }
}

/// Reads a SPIR-V binary as the little-endian words it is made of.
pub fn get_spirv_words(bytes: &[u8]) -> Result<Vec<u32>, SpirvError> {
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(SpirvError::Misaligned);
    }
    Ok(words.iter().copied().map(u32::from_le_bytes).collect())
}

/// Checks the header of a module, then walks its instructions.
pub(super) fn iter_instructions(
    words: &[u32],
) -> Result<impl Iterator<Item = Result<SpirvInstr<'_>, SpirvError>>, SpirvError> {
    if words.len() < HEADER_LEN || words[0] != spirv::MAGIC_NUMBER {
        return Err(SpirvError::MissingMagic);
    }

    // older versions only list inputs and outputs in entry point interfaces, so the bindings and
    // push constants an entry point uses would be unknown
    let version = words[1];
    if version < MIN_VERSION {
        return Err(SpirvError::UnsupportedVersion {
            major: (version >> 16) as u8,
            minor: (version >> 8) as u8,
        });
    }

    let mut at = HEADER_LEN;

    let op_iter = std::iter::from_fn(move || {
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            if count == 0 || at + count > words.len() {
                let error = SpirvError::MalformedInstruction { at };
                // nothing after it can be read
                at = words.len();
                return Some(Err(error));
            }
            let inst = &words[at..at + count];
            at += count;

            if let Some(op) = Op::from_u32(inst[0] & 0xFFFF) {
                return Some(Ok(SpirvInstr { op, words: inst }));
            }
        }
        None
    });

    Ok(op_iter)
}
