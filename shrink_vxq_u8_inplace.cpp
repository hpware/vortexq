#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#pragma pack(push, 1)
struct VXQHeader {
    char magic[4];
    uint32_t version, vocab_size, hidden_size, intermediate_size, num_layers;
    uint32_t num_heads, num_kv_heads, head_dim, max_position_embeddings;
    uint32_t bos_token_id, eos_token_id;
    float rms_norm_eps, rope_theta;
    uint32_t has_qkv_bias, tie_word_embeddings, num_tensors;
    uint64_t codebook_offset, tokenizer_offset, dir_offset;
};
#pragma pack(pop)

struct TensorMeta { std::string name; int qtype, rows, cols; uint64_t offset, nbytes; };

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 127 - 14; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = s | (e << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

static uint16_t f32_to_f16(float x) {
    uint32_t f; memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int e = ((int)((f >> 23) & 0xff) - 127) + 15;
    uint32_t m = f & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    return (uint16_t)(s | (e << 10) | ((m + 0x1000u) >> 13));
}

static std::vector<TensorMeta> parse_dir(const std::string& s) {
    std::vector<TensorMeta> out; size_t i = 0;
    auto sw = [&]() { while (i < s.size() && (s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t'||s[i]==',')) i++; };
    auto ps = [&]() { sw(); if (s[i]!='"') return std::string(); i++; std::string r; while (i<s.size()&&s[i]!='"') { if(s[i]=='\\'&&i+1<s.size()) i++; r.push_back(s[i++]); } if(i<s.size()) i++; return r; };
    auto pu = [&]() { sw(); uint64_t v=0; while (i<s.size()&&s[i]>='0'&&s[i]<='9') v=v*10+(s[i++]-'0'); return v; };
    while (i < s.size()) {
        if (s[i]=='{') {
            i++; TensorMeta m{};
            while (i<s.size()&&s[i]!='}') {
                std::string k=ps(); sw(); if(i<s.size()&&s[i]==':') i++; sw();
                if(k=="name") m.name=ps(); else if(k=="qtype") m.qtype=(int)pu();
                else if(k=="rows") m.rows=(int)pu(); else if(k=="cols") m.cols=(int)pu();
                else if(k=="offset") m.offset=pu(); else if(k=="nbytes") m.nbytes=pu();
                sw();
            }
            if(i<s.size()) i++; out.push_back(m);
        } else i++;
    }
    return out;
}

static void quant_u8(const uint16_t* s_f16, int rows, int ng, std::vector<uint8_t>& out, double& sig_sum, double& err_sum) {
    int nb = rows / 16;
    out.resize((size_t)nb * 2 + (size_t)rows * ng);
    uint16_t* bmax_p = (uint16_t*)out.data();
    uint8_t* q_p = out.data() + (size_t)nb * 2;
    for (int b = 0; b < nb; ++b) {
        float mx = 1e-12f;
        for (int r = 0; r < 16; ++r)
            for (int g = 0; g < ng; ++g)
                mx = fmaxf(mx, f16_to_f32(s_f16[((size_t)(b*16 + r))*ng + g]));
        uint16_t mh = f32_to_f16(mx);
        bmax_p[b] = mh;
        float mf = f16_to_f32(mh);
        float inv = 255.0f / fmaxf(mf, 1e-12f);
        for (int r = 0; r < 16; ++r) {
            size_t row = (size_t)(b*16 + r);
            for (int g = 0; g < ng; ++g) {
                float v = f16_to_f32(s_f16[row*ng + g]);
                int qi = (int)lrintf(v * inv);
                if (qi < 0) qi = 0; if (qi > 255) qi = 255;
                q_p[row*ng + g] = (uint8_t)qi;
                float rec = (float)qi * (mf / 255.0f);
                sig_sum += (double)v * v;
                double e = (double)v - rec;
                err_sum += e * e;
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <model.vxq>\n", argv[0]); return 1; }
    FILE* f = fopen(argv[1], "r+b");
    if (!f) { perror("fopen"); return 1; }
    VXQHeader hdr{};
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) return 1;
    fseeko(f, (off_t)hdr.dir_offset, SEEK_SET);
    uint64_t dlen = 0;
    if (fread(&dlen, 1, 8, f) != 8) return 1;
    std::string dstr(dlen, '\0');
    if (fread(dstr.data(), 1, dlen, f) != dlen) return 1;
    auto metas = parse_dir(dstr);

    std::vector<size_t> order(metas.size());
    for (size_t i = 0; i < metas.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b){ return metas[a].offset < metas[b].offset; });

    uint64_t wpos = metas[order[0]].offset;
    uint64_t orig_end = hdr.dir_offset + 8 + dlen;
    std::vector<uint8_t> buf, s0p, s1p;
    double sig_sum = 0.0, err_sum = 0.0;
    int converted = 0;

    for (size_t idx : order) {
        auto& m = metas[idx];
        wpos = (wpos + 63ULL) & ~63ULL;
        if (wpos > m.offset) { fprintf(stderr, "FATAL: wpos > offset\n"); return 2; }
        bool is_moe = (m.name.find(".moe.gu") != std::string::npos || m.name.find(".moe.dn") != std::string::npos);
        bool can = is_moe && (m.qtype == 15 || m.qtype == 2 || m.qtype == 4) && (m.rows % 16 == 0);
        if (can) {
            int ng = m.cols / 128;
            size_t s_bytes = (size_t)m.rows * ng * 2;
            buf.resize(m.nbytes);
            fseeko(f, (off_t)m.offset, SEEK_SET);
            if (fread(buf.data(), 1, m.nbytes, f) != m.nbytes) return 3;
            fseeko(f, (off_t)wpos, SEEK_SET);
            uint64_t new_nb = 0;
            if (m.qtype == 15 || m.qtype == 2) {
                quant_u8((const uint16_t*)buf.data(), m.rows, ng, s0p, sig_sum, err_sum);
                fwrite(s0p.data(), 1, s0p.size(), f);
                fwrite(buf.data() + s_bytes, 1, m.nbytes - s_bytes, f);
                new_nb = s0p.size() + (m.nbytes - s_bytes);
            } else {
                quant_u8((const uint16_t*)buf.data(), m.rows, ng, s0p, sig_sum, err_sum);
                quant_u8((const uint16_t*)(buf.data() + s_bytes), m.rows, ng, s1p, sig_sum, err_sum);
                fwrite(s0p.data(), 1, s0p.size(), f);
                fwrite(s1p.data(), 1, s1p.size(), f);
                fwrite(buf.data() + 2 * s_bytes, 1, m.nbytes - 2 * s_bytes, f);
                new_nb = s0p.size() + s1p.size() + (m.nbytes - 2 * s_bytes);
            }
            m.qtype |= 64;
            m.offset = wpos;
            m.nbytes = new_nb;
            wpos += new_nb;
            converted++;
        } else {
            if (wpos != m.offset) {
                buf.resize(std::min<uint64_t>(m.nbytes, 16ULL << 20));
                uint64_t rem = m.nbytes, rcur = m.offset, wcur = wpos;
                while (rem > 0) {
                    size_t ch = (size_t)std::min<uint64_t>(rem, buf.size());
                    fseeko(f, (off_t)rcur, SEEK_SET);
                    if (fread(buf.data(), 1, ch, f) != ch) return 4;
                    fseeko(f, (off_t)wcur, SEEK_SET);
                    if (fwrite(buf.data(), 1, ch, f) != ch) return 5;
                    rcur += ch; wcur += ch; rem -= ch;
                }
                m.offset = wpos;
            }
            wpos += m.nbytes;
        }
    }

    wpos = (wpos + 63ULL) & ~63ULL;
    std::string ndir = "[";
    for (size_t i = 0; i < metas.size(); ++i) {
        const auto& m = metas[i];
        char tmp[512];
        snprintf(tmp, sizeof(tmp), "%s{\"name\":\"%s\",\"qtype\":%d,\"rows\":%d,\"cols\":%d,\"offset\":%llu,\"nbytes\":%llu}",
                 i ? "," : "", m.name.c_str(), m.qtype, m.rows, m.cols,
                 (unsigned long long)m.offset, (unsigned long long)m.nbytes);
        ndir += tmp;
    }
    ndir += "]";
    uint64_t ndlen = ndir.size();
    fseeko(f, (off_t)wpos, SEEK_SET);
    fwrite(&ndlen, 1, 8, f);
    fwrite(ndir.data(), 1, ndlen, f);
    uint64_t new_end = wpos + 8 + ndlen;

    hdr.dir_offset = wpos;
    fseeko(f, 0, SEEK_SET);
    fwrite(&hdr, 1, sizeof(hdr), f);
    fflush(f);
    if (ftruncate(fileno(f), (off_t)new_end) != 0) perror("ftruncate");
    fclose(f);

    double snr = 10.0 * log10(fmax(sig_sum, 1e-20) / fmax(err_sum, 1e-20));
    printf("[shrink_u8_inplace] %d tensors shrunk | %.3f GiB -> %.3f GiB (saved %.1f MiB | global SNR=%.2f dB)\n",
           converted, (double)orig_end / (1024.0*1024.0*1024.0), (double)new_end / (1024.0*1024.0*1024.0),
           (double)(orig_end - new_end) / (1024.0*1024.0), snr);
    return 0;
}
