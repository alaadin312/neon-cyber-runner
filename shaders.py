"""
Modern OpenGL 3.3 Core GLSL Shaders & ShaderProgram Wrapper
===========================================================
Includes:
1. Main 3D Scene Shader:
   - Full Blinn-Phong lighting (Ambient + Diffuse + Specular)
   - Directional light (synthwave horizon light) + 2 dynamic point lights
     (player cyan hover glow + track accent magenta pulse)
   - Procedural Synthwave Neon Grid track shader + Retro Striped Sun mode
   - Exponential distance fog for seamless endless track horizon blending
2. 2D Orthographic HUD Shader:
   - Renders translucent panels, speed bars, and procedural pixel font
"""

from OpenGL.GL import (
    GL_COMPILE_STATUS,
    GL_FRAGMENT_SHADER,
    GL_LINK_STATUS,
    GL_TRUE,
    GL_VERTEX_SHADER,
    glAttachShader,
    glCompileShader,
    glCreateProgram,
    glCreateShader,
    glDeleteProgram,
    glDeleteShader,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetShaderInfoLog,
    glGetShaderiv,
    glGetUniformLocation,
    glLinkProgram,
    glShaderSource,
    glUniform1f,
    glUniform1i,
    glUniform3f,
    glUniform3fv,
    glUniform4f,
    glUniformMatrix4fv,
    glUseProgram,
)


SCENE_VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vFragPos;
out vec3 vNormal;
out vec2 vUV;

void main()
{
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vFragPos = worldPos.xyz;
    // Transform normal cleanly even under non-uniform scaling
    vNormal = mat3(transpose(inverse(uModel))) * aNormal;
    vUV = aUV;
    gl_Position = uProjection * uView * worldPos;
}
"""


SCENE_FRAGMENT_SHADER = """
#version 330 core

in vec3 vFragPos;
in vec3 vNormal;
in vec2 vUV;

out vec4 FragColor;

// Camera & environment
uniform vec3 uViewPos;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform float uTime;

// Material properties
uniform vec3 uBaseColor;
uniform vec3 uEmissiveColor;
uniform float uShininess;
uniform float uSpecularStrength;
uniform int uMaterialMode; // 0: Blinn-Phong solid, 1: Neon Grid Track, 2: Synthwave Sun, 3: Neon Grid Floor
uniform float uScrollOffset;

// Directional light (global synthwave horizon light)
uniform vec3 uDirLightDir;
uniform vec3 uDirLightColor;

// Dynamic Point Light 0 (follows player's hover thruster)
uniform vec3 uPointLightPos0;
uniform vec3 uPointLightColor0;

// Dynamic Point Light 1 (nearest energy gate / accent beacon)
uniform vec3 uPointLightPos1;
uniform vec3 uPointLightColor1;

// Compute Blinn-Phong lighting for a directional light
void calcDirLight(
    vec3 normal, vec3 viewDir, vec3 baseColor,
    out vec3 ambientOut, out vec3 diffuseOut, out vec3 specularOut
)
{
    vec3 lightDir = normalize(-uDirLightDir);
    float diff = max(dot(normal, lightDir), 0.0);

    // Blinn-Phong halfway vector
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), max(uShininess, 2.0));

    ambientOut  = 0.22 * uDirLightColor * baseColor;
    diffuseOut  = 0.85 * diff * uDirLightColor * baseColor;
    specularOut = uSpecularStrength * spec * uDirLightColor;
}

// Compute Blinn-Phong lighting for an attenuated point light
void calcPointLight(
    vec3 lightPos, vec3 lightColor, vec3 normal, vec3 fragPos, vec3 viewDir, vec3 baseColor,
    out vec3 diffuseOut, out vec3 specularOut
)
{
    vec3 toLight = lightPos - fragPos;
    float dist = length(toLight);
    vec3 lightDir = toLight / max(dist, 0.0001);

    float diff = max(dot(normal, lightDir), 0.0);

    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), max(uShininess, 2.0));

    // Quadratic attenuation
    float attenuation = 1.0 / (1.0 + 0.09 * dist + 0.028 * dist * dist);

    diffuseOut  = diff * lightColor * baseColor * attenuation;
    specularOut = uSpecularStrength * spec * lightColor * attenuation;
}

void main()
{
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uViewPos - vFragPos);

    // Mode 2: Retro Synthwave Striped Sun (unlit emissive landmark on horizon)
    if (uMaterialMode == 2)
    {
        float y = clamp(vUV.y, 0.0, 1.0);
        // Gradient from warm yellow-orange top to hot magenta bottom
        vec3 sunColor = mix(vec3(1.0, 0.08, 0.55), vec3(1.0, 0.82, 0.18), y);
        // Classic horizontal synthwave scanline cutouts on lower half
        if (y < 0.58)
        {
            float band = fract(y * 16.0 - uTime * 0.25);
            float cutWidth = mix(0.45, 0.08, y / 0.58);
            if (band < cutWidth)
            {
                discard;
            }
        }
        FragColor = vec4(sunColor * 1.25, 1.0);
        return;
    }

    vec3 baseColor = uBaseColor;
    vec3 emissive = uEmissiveColor;

    // Mode 1: Main 3-lane Cyber Track with procedural glowing lane dividers & grid
    if (uMaterialMode == 1)
    {
        // Track width spans x in [-4.0, +4.0], lane boundaries at +/- 1.2 and edges at +/- 3.85
        float x = vFragPos.x;
        float zScroll = vFragPos.z + uScrollOffset;

        // Subtle longitudinal grid lines + transverse cyber speed lines
        float zGrid = abs(fract(zScroll * 0.25) - 0.5);
        float zLine = smoothstep(0.055, 0.012, zGrid);

        // Outer neon magenta curb rails
        float outerEdge = smoothstep(3.55, 3.82, abs(x));
        // Lane divider cyan strips at x = -1.2 and x = +1.2
        float laneDist = min(abs(x - 1.2), abs(x + 1.2));
        float laneLine = smoothstep(0.09, 0.025, laneDist);
        // Dashed accent down center of each lane
        float centerDist = min(abs(x), min(abs(x - 2.4), abs(x + 2.4)));
        float dashMask = step(0.45, fract(zScroll * 0.18));
        float centerDash = smoothstep(0.045, 0.015, centerDist) * dashMask * 0.45;

        baseColor = vec3(0.06, 0.05, 0.13);
        emissive += vec3(0.0, 0.85, 1.0) * (laneLine * 0.95 + centerDash);
        emissive += vec3(1.0, 0.12, 0.72) * (outerEdge * 1.25);
        emissive += vec3(0.28, 0.10, 0.55) * (zLine * 0.55);
    }
    // Mode 3: Outer Synthwave Horizon Grid Ground (left & right of track)
    else if (uMaterialMode == 3)
    {
        float xGrid = abs(fract(vFragPos.x * 0.28) - 0.5);
        float zGrid = abs(fract((vFragPos.z + uScrollOffset) * 0.28) - 0.5);
        float line = max(smoothstep(0.05, 0.01, xGrid), smoothstep(0.05, 0.01, zGrid));

        baseColor = vec3(0.03, 0.015, 0.08);
        emissive += vec3(0.65, 0.08, 0.85) * line * 0.85;
    }

    // Evaluate Blinn-Phong terms
    vec3 ambDir, diffDir, specDir;
    calcDirLight(N, V, baseColor, ambDir, diffDir, specDir);

    vec3 diffP0, specP0;
    calcPointLight(uPointLightPos0, uPointLightColor0, N, vFragPos, V, baseColor, diffP0, specP0);

    vec3 diffP1, specP1;
    calcPointLight(uPointLightPos1, uPointLightColor1, N, vFragPos, V, baseColor, diffP1, specP1);

    vec3 totalAmbient  = ambDir;
    vec3 totalDiffuse  = diffDir + diffP0 + diffP1;
    vec3 totalSpecular = specDir + specP0 + specP1;

    vec3 litColor = totalAmbient + totalDiffuse + totalSpecular + emissive;

    // Exponential squared distance fog for atmospheric depth
    float dist = length(uViewPos - vFragPos);
    float fogFactor = exp(-pow(dist * uFogDensity, 2.0));
    fogFactor = clamp(fogFactor, 0.0, 1.0);

    vec3 finalColor = mix(uFogColor, litColor, fogFactor);
    FragColor = vec4(finalColor, 1.0);
}
"""


HUD_VERTEX_SHADER = """
#version 330 core

layout (location = 0) in vec2 aPos;
layout (location = 1) in vec4 aColor;

uniform mat4 uProjection;

out vec4 vColor;

void main()
{
    vColor = aColor;
    gl_Position = uProjection * vec4(aPos, 0.0, 1.0);
}
"""


HUD_FRAGMENT_SHADER = """
#version 330 core

in vec4 vColor;
out vec4 FragColor;

void main()
{
    FragColor = vColor;
}
"""


class ShaderProgram:
    """Compiles, links, and caches uniform locations for a GLSL shader program."""

    def __init__(self, vertex_src: str, fragment_src: str):
        vs = self._compile_shader(vertex_src, GL_VERTEX_SHADER)
        fs = self._compile_shader(fragment_src, GL_FRAGMENT_SHADER)

        self.program_id = glCreateProgram()
        glAttachShader(self.program_id, vs)
        glAttachShader(self.program_id, fs)
        glLinkProgram(self.program_id)

        linked = glGetProgramiv(self.program_id, GL_LINK_STATUS)
        if not linked:
            log = glGetProgramInfoLog(self.program_id)
            raise RuntimeError(f"Shader program link error:\n{log.decode('utf-8', errors='replace')}")

        glDeleteShader(vs)
        glDeleteShader(fs)
        self._uniform_cache: dict[str, int] = {}

    @staticmethod
    def _compile_shader(source: str, shader_type: int) -> int:
        shader = glCreateShader(shader_type)
        glShaderSource(shader, source)
        glCompileShader(shader)
        compiled = glGetShaderiv(shader, GL_COMPILE_STATUS)
        if not compiled:
            log = glGetShaderInfoLog(shader)
            kind = "VERTEX" if shader_type == GL_VERTEX_SHADER else "FRAGMENT"
            raise RuntimeError(f"{kind} shader compile error:\n{log.decode('utf-8', errors='replace')}")
        return shader

    def use(self) -> None:
        glUseProgram(self.program_id)

    def _loc(self, name: str) -> int:
        if name not in self._uniform_cache:
            self._uniform_cache[name] = glGetUniformLocation(self.program_id, name)
        return self._uniform_cache[name]

    def set_int(self, name: str, value: int) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform1i(loc, value)

    def set_float(self, name: str, value: float) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform1f(loc, value)

    def set_vec3(self, name: str, x: float, y: float, z: float) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform3f(loc, x, y, z)

    def set_vec3_array(self, name: str, vec) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform3fv(loc, 1, vec)

    def set_vec4(self, name: str, x: float, y: float, z: float, w: float) -> None:
        loc = self._loc(name)
        if loc != -1:
            glUniform4f(loc, x, y, z, w)

    def set_mat4(self, name: str, mat) -> None:
        loc = self._loc(name)
        if loc != -1:
            # GL_TRUE transposes our row-major NumPy matrix to OpenGL's column-major layout
            glUniformMatrix4fv(loc, 1, GL_TRUE, mat)

    def delete(self) -> None:
        if self.program_id:
            glDeleteProgram(self.program_id)
            self.program_id = 0
