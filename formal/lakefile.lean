import Lake
open Lake DSL

package cfsd_formal where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib CFSD where
  roots := #[`CFSD]
