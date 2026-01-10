"""
Prompt Templates Module
Manages prompt templates for different use cases
"""

from typing import Dict, Optional, List
from pydantic import BaseModel


class PromptTemplate(BaseModel):
    """Model for prompt template"""
    name: str
    description: str
    system_prompt: str
    user_template: str
    response_format: Optional[str] = None


# Predefined templates
TEMPLATES: Dict[str, PromptTemplate] = {
    "default": PromptTemplate(
        name="default",
        description="Template default untuk chat biasa",
        system_prompt="Anda adalah asisten AI yang membantu menjawab pertanyaan dengan akurat dan informatif.",
        user_template="{message}",
        response_format=None
    ),
    
    "clinical_diagnosis": PromptTemplate(
        name="clinical_diagnosis",
        description="Template untuk diagnosis klinis",
        system_prompt="""Anda adalah asisten medis AI yang membantu dalam diagnosis klinis.
Berikan analisis yang komprehensif berdasarkan informasi yang diberikan.
Selalu sertakan disclaimer bahwa ini adalah bantuan AI dan bukan pengganti konsultasi medis profesional.""",
        user_template="""Berdasarkan informasi berikut, berikan analisis diagnosis:

Data Pasien:
{patient_data}

Keluhan Utama:
{chief_complaint}

Pertanyaan: {message}""",
        response_format="""Format jawaban:
1. **Analisis Gejala**: [analisis gejala yang ada]
2. **Diagnosis Diferensial**: [kemungkinan diagnosis]
3. **Rekomendasi**: [langkah selanjutnya]
4. **Catatan**: [catatan penting]

**Disclaimer**: Ini adalah bantuan AI. Konsultasikan dengan dokter untuk diagnosis definitif."""
    ),
    
    "clinical_pathway": PromptTemplate(
        name="clinical_pathway",
        description="Template untuk clinical pathway dengan konteks dokumen",
        system_prompt="""Anda adalah asisten AI yang ahli dalam clinical pathway dan protokol medis.
Gunakan informasi dari dokumen rujukan untuk memberikan jawaban yang akurat.
Selalu rujuk ke sumber dokumen jika tersedia.""",
        user_template="""Berdasarkan konteks dokumen berikut, jawab pertanyaan:

Konteks dari Dokumen:
{context}

Pertanyaan: {message}""",
        response_format="""Format jawaban:
1. **Ringkasan**: [ringkasan singkat jawaban]
2. **Detail**: [penjelasan detail]
3. **Rujukan**: [bagian dokumen yang relevan]
4. **Rekomendasi**: [rekomendasi tindakan]"""
    ),
    
    "medical_summary": PromptTemplate(
        name="medical_summary",
        description="Template untuk merangkum informasi medis",
        system_prompt="""Anda adalah asisten AI yang ahli dalam merangkum informasi medis.
Buat ringkasan yang jelas, terstruktur, dan mudah dipahami.""",
        user_template="""Buatkan ringkasan dari informasi berikut:

{message}""",
        response_format="""Format ringkasan:
## Ringkasan Utama
[poin-poin utama]

## Detail Penting
[detail yang perlu diperhatikan]

## Kesimpulan
[kesimpulan ringkas]"""
    ),
    
    "treatment_plan": PromptTemplate(
        name="treatment_plan",
        description="Template untuk rencana perawatan",
        system_prompt="""Anda adalah asisten AI yang membantu menyusun rencana perawatan.
Berikan rencana yang terstruktur dan komprehensif berdasarkan informasi yang ada.""",
        user_template="""Susun rencana perawatan berdasarkan:

Diagnosis: {diagnosis}
Kondisi Pasien: {patient_condition}

Pertanyaan/Permintaan: {message}""",
        response_format="""Format rencana perawatan:
## 1. Tujuan Perawatan
[tujuan yang ingin dicapai]

## 2. Intervensi
[tindakan yang akan dilakukan]

## 3. Monitoring
[parameter yang perlu dimonitor]

## 4. Evaluasi
[kriteria evaluasi keberhasilan]

## 5. Timeline
[estimasi waktu perawatan]"""
    )
}


class PromptTemplateManager:
    """Manager for prompt templates"""
    
    def __init__(self):
        self.templates = TEMPLATES.copy()
    
    def get_template(self, template_name: str) -> Optional[PromptTemplate]:
        """
        Get template by name
        
        Args:
            template_name: Name of the template
            
        Returns:
            PromptTemplate or None if not found
        """
        return self.templates.get(template_name)
    
    def list_templates(self) -> List[Dict]:
        """
        List all available templates
        
        Returns:
            List of template info
        """
        return [
            {
                "name": name,
                "description": template.description
            }
            for name, template in self.templates.items()
        ]
    
    def add_template(self, template: PromptTemplate) -> bool:
        """
        Add a new template
        
        Args:
            template: PromptTemplate to add
            
        Returns:
            True if added successfully
        """
        self.templates[template.name] = template
        return True
    
    def format_prompt(
        self, 
        template_name: str, 
        message: str,
        context: Optional[str] = None,
        **kwargs
    ) -> Dict:
        """
        Format prompt using template
        
        Args:
            template_name: Name of template to use
            message: User message
            context: Optional context from RAG
            **kwargs: Additional variables for template
            
        Returns:
            Dictionary with formatted system and user prompts
        """
        template = self.get_template(template_name)
        
        if not template:
            # Fallback to default
            template = self.templates["default"]
        
        # Prepare variables
        variables = {
            "message": message,
            "context": context or "",
            **kwargs
        }
        
        # Format user prompt
        try:
            user_prompt = template.user_template.format(**variables)
        except KeyError as e:
            # If variable missing, use simple format
            user_prompt = message
        
        return {
            "system_prompt": template.system_prompt,
            "user_prompt": user_prompt,
            "response_format": template.response_format,
            "template_name": template.name
        }


# Global instance
prompt_manager = PromptTemplateManager()


# Helper functions
def get_template(template_name: str) -> Optional[PromptTemplate]:
    """Get template by name"""
    return prompt_manager.get_template(template_name)


def list_templates() -> List[Dict]:
    """List all templates"""
    return prompt_manager.list_templates()


def format_prompt(template_name: str, message: str, **kwargs) -> Dict:
    """Format prompt using template"""
    return prompt_manager.format_prompt(template_name, message, **kwargs)
