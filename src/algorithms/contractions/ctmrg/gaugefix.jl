# Gauge fixing contractions
# -------------------------

# corners

"""
$(SIGNATURES)

Multiply corner tensor with incoming and outgoing bond gauges.

```
    corner -- σ_in --in
      |
     σ_out
      |
     out
```
"""
function fix_gauge_corner(
        corner::CTMRGCornerTensor, σ_out::CTMRGCornerTensor, σ_in::CTMRGCornerTensor, allocator
    )
    return @autoopt @tensor allocator = allocator corner_fix[χ_out; χ_in] :=
        σ_out[χ_out; χ1] * corner[χ1; χ2] * conj(σ_in[χ_in; χ2])
end

# edges

"""
$(SIGNATURES)

Multiply edge tensor with incoming and outgoing bond gauges.

```
    out-- σ_out -- edge -- σ_in --in
                    |
```
"""
@generated function fix_gauge_edge(
        edge::CTMRGEdgeTensor{T, S, N}, σ_out::CTMRGCornerTensor, σ_in::CTMRGCornerTensor, allocator
    ) where {T, S, N}
    edge_fix_e = tensorexpr(
        :edge_fix,
        (envlabel(:out), ntuple(i -> virtuallabel(i), N - 1)...),
        (envlabel(:in),),
    )
    edge_e = tensorexpr(
        :edge, (envlabel(1), ntuple(i -> virtuallabel(i), N - 1)...), (envlabel(2),)
    )
    σ_out_e = tensorexpr(:σ_out, (envlabel(:out),), (envlabel(1),))
    σ_in_e = tensorexpr(:σ_in, (envlabel(:in),), (envlabel(2),))
    return macroexpand(
        @__MODULE__,
        :(return @autoopt @tensor allocator = allocator $edge_fix_e := $σ_out_e * $edge_e * conj($σ_in_e)),
    )
end
