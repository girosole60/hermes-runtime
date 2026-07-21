"""
Patches for Hermes — intercept at the outermost entry point.

Instead of monkey-patching internal functions (which can break on Hermes upgrades),
patch the single entry point: system_prompt.build_system_prompt_parts.

This is the outermost funnel through which ALL system prompt construction flows.
Patching here catches every prompt build and survives most internal refactors.
"""

from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger(__name__)

_router: Any = None
_compiler: Any = None
_manifest_text: str = ""
_original_build_system_prompt_parts = None
_patches_applied: bool = False


def init(router, compiler, manifest_text: str):
    global _router, _compiler, _manifest_text
    _router = router
    _compiler = compiler
    _manifest_text = manifest_text


def apply_patches():
    """Patch the single outermost entry point: build_system_prompt_parts."""
    global _patches_applied, _original_build_system_prompt_parts
    if _patches_applied:
        return
    
    try:
        import agent.system_prompt as sp
        
        # Save original
        _original_build_system_prompt_parts = sp.build_system_prompt_parts
        
        def _patched_build_prompt_parts(agent, **kwargs):
            """Intercepted build_system_prompt_parts — injects context router."""
            parts = _original_build_system_prompt_parts(agent, **kwargs)
            if parts is None:
                return None
            
            # The returned structure varies by version.
            # In Hermes: parts is a dict with keys like 'stable', 'context', 'volatile'
            # We inject our routing hint into the stable part.
            if isinstance(parts, dict):
                # Inject intent hint
                # The three sections are typically lists of strings
                for section_name in ('stable', 'context', 'volatile'):
                    section = parts.get(section_name)
                    if section is not None and isinstance(section, list):
                        # Inject at the very beginning of stable
                        intent = getattr(_router, '_last_intent', None) or 'unknown'
                        locked = getattr(_router, 'is_locked', False)
                        if locked:
                            hint = "<!-- context-router: intent=%s (locked) -->" % intent
                        else:
                            hint = "<!-- context-router: intent=%s -->" % intent
                        # Only inject once
                        if not any(hint in item for item in section if isinstance(item, str)):
                            section.insert(0, hint)
                        break
            
            return parts
        
        setattr(sp, 'build_system_prompt_parts', _patched_build_prompt_parts)
        _patches_applied = True
        logger.info("context-router: patch applied at system_prompt.build_system_prompt_parts")
        
    except Exception as e:
        logger.warning("context-router: failed to patch outermost entry point: %s", e)
        # Try inner function as fallback
        _patch_inner_fallback()


def revert_patches():
    """Revert the patch."""
    global _patches_applied
    if _original_build_system_prompt_parts is not None:
        try:
            import agent.system_prompt as sp
            setattr(sp, 'build_system_prompt_parts', _original_build_system_prompt_parts)
        except Exception as e:
            logger.warning("context-router: failed to revert: %s", e)
    _patches_applied = False


def _patch_inner_fallback():
    """Fallback: patch build_skills_system_prompt if outermost fails."""
    global _patches_applied
    try:
        from agent import prompt_builder as pb
        original = pb.build_skills_system_prompt
        
        def _patched_skills(*args, **kwargs):
            if _router is None:
                return original(*args, **kwargs)
            intent = getattr(_router, '_last_intent', None) or 'chat'
            if intent == 'chat' and getattr(_router, 'should_compact', lambda: False)():
                return ''
            return _manifest_text or original(*args, **kwargs)
        
        setattr(pb, 'build_skills_system_prompt', _patched_skills)
        _patched_system_prompt_parts = True
        logger.info("context-router: fallback patch applied")
    except Exception as e:
        logger.warning("context-router: fallback patch also failed: %s", e)
