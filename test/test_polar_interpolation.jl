using Test
using Dedalus

@testset "Axisymmetric polar interpolation" begin
    @testset "$ctor T=$T Nphi=$Nphi scale=$scale" for
        ctor in (DiskBasis, AnnulusBasis), T in (Float64, ComplexF64),
            Nphi in (1, 2), scale in (1.0, 1.5)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = ctor === DiskBasis ?
            ctor(c, (Nphi, 8), T; radius = 1.0, dealias = (scale, scale)) :
            ctor(c, (Nphi, 8), T; radii = (0.5, 1.0), dealias = (scale, scale))
        _, r = local_grids(d, b; scales = scale)
        f = Field(d; bases = (b,), dtype = T)
        preset_scales!(f, scale)
        f["g"] = r .^ 2
        a = evaluate(interpolate(f; phi = 0.3))
        @test a["g"] ≈ r .^ 2 atol = 1.0e-12
        @test f["g"] ≈ r .^ 2 atol = 1.0e-12
        f["g"] = 2 .* r .^ 2
        @test evaluate(interpolate(f; phi = 1.7))["g"] ≈ 2 .* r .^ 2 atol = 1.0e-12
        @test a["g"] ≈ r .^ 2 atol = 1.0e-12
        @test only(evaluate(interpolate(f; phi = 0.3, r = 0.75))["g"]) ≈ 2 * 0.75^2 atol = 1.0e-12
    end
end

@testset "Composed polar operations" begin
    @testset "Fixed-azimuth values reject operators $ctor T=$T" for
        ctor in (DiskBasis, AnnulusBasis), T in (Float64, ComplexF64)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = ctor === DiskBasis ? ctor(c, (16, 8), T; radius = 1.0) : ctor(c, (16, 8), T; radii = (0.5, 1.0))
        phi, r = local_grids(d, b)
        f = Field(d; bases = (b,), dtype = T)
        f["g"] = r .* cos.(phi)
        a = evaluate(interpolate(f; phi = 0.3))
        @test a["g"] ≈ r .* cos(0.3) atol = 1.0e-12
        for operand in (a, interpolate(f; phi = 0.3))
            @test_throws ArgumentError evaluate(2 * operand)
            @test_throws ArgumentError evaluate(operand + operand)
            @test_throws ArgumentError evaluate(operand * f)
            @test_throws ArgumentError evaluate(interpolate(2 * operand; r = 0.61))
        end
        @test evaluate(2 * Dedalus.grid_op(f))["g"] ≈ 2 .* r .* cos.(phi) atol = 1.0e-12
    end

    @testset "Azimuthal and radial field products $ctor T=$T" for
        ctor in (DiskBasis, AnnulusBasis), T in (Float64, ComplexF64)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = ctor === DiskBasis ? ctor(c, (16, 8), T; radius = 1.0) : ctor(c, (16, 8), T; radii = (0.5, 1.5))
        phi, _ = local_grids(d, b)
        _, r = local_grids(d, Dedalus.radial_basis(b))
        f = Field(d; bases = (Dedalus.S1_basis(b),), dtype = T)
        g = Field(d; bases = (Dedalus.radial_basis(b),), dtype = T)
        f["g"] = cos.(phi)
        g["g"] = r .^ 2
        for product in (f * g, g * f)
            h = evaluate(product)
            @test h["g"] ≈ r .^ 2 .* cos.(phi) atol = 1.0e-12
            h["c"]
            @test h["g"] ≈ r .^ 2 .* cos.(phi) atol = 1.0e-12
        end
    end
end

@testset "Coarse-grid fixed-azimuth interpolation" begin
    @testset "$ctor T=$T Nphi=$Nphi" for
        ctor in (DiskBasis, AnnulusBasis), T in (Float64, ComplexF64), Nphi in (16, 8)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = ctor === DiskBasis ?
            ctor(c, (Nphi, 8), T; radius = 1.0, dealias = (0.5, 1.0)) :
            ctor(c, (Nphi, 8), T; radii = (0.5, 1.0), dealias = (0.5, 1.0))
        phi, r = local_grids(d, b; scales = (0.5, 1.0))
        f = Field(d; bases = (b,), dtype = T)
        preset_scales!(f, (0.5, 1.0))
        f["g"] = 2 .+ r .* cos.(phi)
        @test evaluate(interpolate(f; phi = pi / 4))["g"] ≈ 2 .+ r .* cos(pi / 4) atol = 1.0e-12
        if T === ComplexF64
            f["g"] = 2 .+ r .* exp.(im .* phi)
            @test evaluate(interpolate(f; phi = pi / 4))["g"] ≈ 2 .+ r .* exp(im * pi / 4) atol = 1.0e-12
        end
    end
end

@testset "Fixed-azimuth output buffer validation" begin
    @testset "$ctor T=$T" for ctor in (DiskBasis, AnnulusBasis), T in (Float64, ComplexF64)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = ctor === DiskBasis ? ctor(c, (16, 8), T; radius = 1.0) : ctor(c, (16, 8), T; radii = (0.5, 1.0))
        phi, r = local_grids(d, b)
        f = Field(d; bases = (b,), dtype = T)
        f["g"] = r .* cos.(phi)

        plain_out = Field(d; bases = (Dedalus.radial_basis(b),), dtype = T)
        @test_throws ArgumentError Interpolate(f, c.coords[1], 0.24; out = plain_out)
        op_mut = Interpolate(f, c.coords[1], 0.24)
        op_mut.out = plain_out
        @test_throws ArgumentError evaluate(op_mut)

        locked_out = LockedField(d; bases = (Dedalus.radial_basis(b),), dtype = T)
        res = evaluate(Interpolate(f, c.coords[1], 0.24; out = locked_out))
        @test res === locked_out
        @test locked_out["g"] ≈ r .* cos(0.24) atol = 1.0e-12
        @test_throws ArgumentError locked_out["c"]
        @test_throws ArgumentError Interpolate(locked_out, c.coords[2], 0.0)
        @test_throws ArgumentError evaluate(2 * locked_out)
    end
end
